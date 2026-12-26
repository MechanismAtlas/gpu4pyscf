# Licensed under the Apache License, Version 2.0.
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import shards
from labels import fingerprint


def geom(i):
    n = 2 + 2*(i % 9)
    return dict(id=f'm-{i}', charge=0, multiplicity=1, numbers=[1]*n,
                positions_A=[[float(j), .05 * i, 1.] for j in range(n)])


def pred(g, method='default'):
    return dict(id=g['id'], geometry_sha256=fingerprint(g), method=method, converged=True,
                energy_Ha=0., gradient_Ha_Bohr=[[0., 0., 0.]]*len(g['numbers']))


def load(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def save(path, rows):
    path.write_bytes(b''.join(map(shards.encode, rows)))


class Shards(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / 'inputs'
        self.out = self.root / 'out'
        self.result = self.root / 'result'
        # The split only needs shell dimensions. Avoid loading PySCF here.
        def bucket(g, workers, response):
            n = len(g['numbers'])
            return min(workers, 2 if response else (1, 2, 4, 6)[n//2 % 4]), n**3 * 1000000
        mock = patch.object(shards, 'bucket', bucket)
        mock.start()
        self.addCleanup(mock.stop)
        save(self.src, [geom(i) for i in range(27)])

    def split(self, **kw):
        return shards.split(self.src, self.out, 3, window=5, **kw)

    def files(self):
        return sorted(self.out.glob('w*-r*.jsonl'))

    def fill(self, method='default'):
        for path in self.files():
            folder = self.result / path.stem
            folder.mkdir(parents=True)
            rows = []
            for i, g in enumerate(load(path)[::-1]):
                k = shards.bucket(g, 6, method == 'grid')[0]
                rows.append(dict(pred(g, method), start=i+1., end=i+2., cycles=2, seconds=.9,
                                 worker=0, tile=0, limit=k))
            save(folder / 'predictions.jsonl', rows)
            n = len(rows)
            limits = Counter(str(row['limit']) for row in rows)
            stats = dict(attempted=n, converged=n, by_worker_limit=limits, tiles=1,
                         end_to_end_s=n + 2., evaluation_wall_s=n, evaluation_converged_per_hour=3600.,
                         end_to_end_converged_per_hour=3600*n/(n+2.))
            save(folder / 'summary.json', [stats])

    def test_balanced_and_reproducible(self):
        p = self.split(distinct=True)
        self.assertEqual(p['records'], 27)
        self.assertEqual(p['waves'], 2)
        self.assertEqual(len(self.files()), 6)
        self.assertEqual(Counter(len(load(f)) for f in self.files()), {4: 3, 5: 3})
        actual = [g for f in self.files() for g in load(f)]
        self.assertEqual(sorted(map(shards.encode, actual)), sorted(map(shards.encode, load(self.src))))
        self.assertEqual(shards.verify(self.out)['manifest_sha256'], p['manifest_sha256'])
        with self.assertRaises(FileExistsError):
            self.split(distinct=True)
        self.assertEqual(self.split(distinct=True, resume=True), p)
        with self.assertRaises(FileExistsError):
            self.split(resume=True)
        save(self.src, load(self.src)[::-1])
        with self.assertRaises(FileExistsError):
            self.split(distinct=True, resume=True)

    def test_more_ranks_than_inputs_and_no_final_newline(self):
        self.src.write_bytes(shards.encode(geom(1)).rstrip())
        plan = self.split()
        self.assertEqual((plan['ranks'], plan['waves']), (1, 1))
        self.assertEqual(shards.verify(self.out)['records'], 1)

    def test_bad_arguments(self):
        self.src.write_bytes(b'')
        for ranks, size, workers in ((0, 3, 1), (1, 0, 1), (1, 5, 7), (1, 3, 1)):
            with self.assertRaises(ValueError):
                shards.split(self.src, self.out, ranks, size, workers)

    def test_partial_publish_replay_and_mismatch(self):
        orig = shards.publish
        n = 0
        def fail(src, dst, resume):
            nonlocal n
            n += 1
            if n == 5:
                raise InterruptedError
            orig(src, dst, resume)
        with patch.object(shards, 'publish', fail):
            with self.assertRaises(InterruptedError):
                self.split()
        self.assertEqual(len(self.files()), 3)
        self.assertFalse((self.out / 'manifest.jsonl').exists())
        with self.assertRaises(FileNotFoundError):
            shards.verify(self.out)
        one = self.files()[0]
        inode = one.stat().st_ino
        self.split(resume=True)
        self.assertEqual(inode, one.stat().st_ino)
        self.assertEqual(shards.verify(self.out)['records'], 27)
        one.write_bytes(one.read_bytes() + b' ')
        with self.assertRaises(ValueError):
            shards.verify(self.out)
        with self.assertRaises(FileExistsError):
            self.split(resume=True)

    def test_duplicate_id_across_waves(self):
        rows = load(self.src)
        rows[-1]['id'] = rows[0]['id']
        save(self.src, rows)
        with self.assertRaisesRegex(ValueError, 'Repeated identity'):
            self.split()
        self.assertFalse((self.out / 'manifest.jsonl').exists())

    def test_repeated_geometry_different_id(self):
        rows = load(self.src)
        rows[-1] = dict(rows[0], id='changed')
        save(self.src, rows)
        with self.assertRaisesRegex(ValueError, 'Repeated identity'):
            self.split(distinct=True)
        shards.split(self.src, self.root / 'ok', 2)

    def test_input_restrictions(self):
        bad = [
            shards.encode(dict(geom(1), energy_eV=-1.0)),
            shards.encode(dict(geom(1), id='  ')),
            b'{"id":"one","id":"two"}\n',
            shards.encode(geom(1)).replace(b'0.05', b'NaN'),
            shards.encode(dict(geom(1), positions_A=[])),
        ]
        for i, line in enumerate(bad):
            self.src.write_bytes(line)
            with self.assertRaises(ValueError):
                shards.split(self.src, self.root / str(i), 1)

    def test_input_change_between_passes(self):
        original = shards.source
        def mutate(inputs, *args):
            save(inputs, load(inputs)[::-1])
            return original(inputs, *args)
        with patch.object(shards, 'source', mutate):
            with self.assertRaisesRegex(ValueError, 'changed during'):
                self.split()
        self.assertFalse((self.out / 'manifest.jsonl').exists())

    def test_source_replay(self):
        self.split()
        self.assertTrue(shards.verify(self.out, inputs=self.src)['source'])
        data = self.src.read_bytes()
        self.src.write_bytes(b' ' + data)
        with self.assertRaisesRegex(ValueError, 'changed during'):
            shards.verify(self.out, inputs=self.src)
        self.src.write_bytes(data)
        changed = load(self.src)
        changed[0]['positions_A'][0][0] += .02
        save(self.src, changed)
        with self.assertRaisesRegex(ValueError, 'differs from original'):
            shards.verify(self.out, inputs=self.src)
        with self.assertRaises(ValueError):
            self.split(workers=5, resume=True)

    def test_edited_manifest(self):
        self.split()
        index = self.out / 'manifest.jsonl'
        rows = load(index)
        for changed in (rows[:-1], rows + [rows[0]], rows[::-1],
                        [dict(rows[0], name='../other')] + rows[1:]):
            save(index, changed)
            with self.assertRaises(ValueError):
                shards.verify(self.out)

    def test_outputs(self):
        self.split()
        self.fill()
        self.assertTrue(shards.verify(self.out, self.result)['predictions'])
        path = self.result / self.files()[0].stem / 'predictions.jsonl'
        rows = load(path)
        for changed in (rows[:-1], rows + [rows[0]], [dict(rows[0], converged=False)] + rows[1:],
                        [dict(rows[0], gradient_Ha_Bohr=[])] + rows[1:],
                        [dict(rows[0], geometry_sha256='wrong')] + rows[1:],
                        [dict(rows[0], method='fp64')] + rows[1:],
                        [dict(rows[0], id='unknown')] + rows[1:]):
            save(path, changed)
            with self.assertRaises(ValueError):
                shards.verify(self.out, self.result)
        save(path, rows)
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            shards.verify(self.out, self.result)

    def test_single_record_shards(self):
        shards.split(self.src, self.out, 8, window=1)
        self.assertEqual(len(self.files()), 27)
        self.fill()
        self.assertEqual(shards.verify(self.out, self.result, inputs=self.src)['records'], 27)

    def test_distinct_signed_zero_and_spin_default(self):
        g = geom(0)
        h = dict(geom(0), id='different', unrestricted_singlet=False)
        h['positions_A'][0][0] = -0.
        save(self.src, [g, h])
        with self.assertRaisesRegex(ValueError, 'Repeated identity'):
            self.split(distinct=True)

    def test_duplicate_across_waves_even_if_manifest_rehashed(self):
        self.split()
        first, last = self.files()[0], self.files()[-1]
        rows = load(last)
        rows[-1]['id'] = load(first)[0]['id']
        save(last, rows)
        manifest = self.out / 'manifest.jsonl'
        entries = load(manifest)
        entries[-1]['sha256'] = shards.digest(last)
        save(manifest, entries)
        with self.assertRaisesRegex(ValueError, 'Repeated identity'):
            shards.verify(self.out)

    def test_incomplete_attempt_or_fake_summary(self):
        self.split()
        self.fill()
        folder = self.result / self.files()[0].stem
        path = folder / 'summary.json'
        original, = load(path)
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'No completed'):
            shards.verify(self.out, self.result)
        for change in (dict(converged=0), dict(attempted=True), dict(by_worker_limit={}),
                       dict(tiles=0), dict(evaluation_wall_s=100.), dict(launched_workers=[1]),
                       dict(setup_s=2., teardown_s=1.), dict(end_to_end_converged_per_hour=.1)):
            with self.subTest(change=change):
                save(path, [dict(original, **change)])
                with self.assertRaises(ValueError):
                    shards.verify(self.out, self.result)

    def test_bad_results(self):
        self.split()
        self.fill()
        path = self.result / self.files()[0].stem / 'predictions.jsonl'
        rows = load(path)
        for field in ('gradient_Ha_Bohr', 'energy_Ha', 'geometry_sha256', 'converged', 'cycles'):
            first = dict(rows[0])
            del first[field]
            save(path, [first] + rows[1:])
            with self.assertRaises(ValueError):
                shards.verify(self.out, self.result)
        for change in (dict(cycles=True), dict(cycles=0), dict(tile=1), dict(worker=-1),
                       dict(start=2., end=3.), dict(seconds=2.), dict(limit=5),
                       dict(source_attempt=1), dict(sha256='0'*64), dict(energy_Ha=True)):
            save(path, [dict(rows[0], **change)] + rows[1:])
            with self.assertRaises(ValueError):
                shards.verify(self.out, self.result)
        valid = shards.encode(rows[0])
        tail = b''.join(map(shards.encode, rows[1:]))
        for bad in (b'NaN', b'Infinity', b'-Infinity', b'1e999', b'true', b'null', b'"0.0"'):
            path.write_bytes(valid.replace(b'[[0.0,', b'[[' + bad + b',', 1) + tail)
            with self.assertRaises(ValueError):
                shards.verify(self.out, self.result)
        path.write_bytes(b'{"converged":false,' + valid[1:] + tail)
        with self.assertRaisesRegex(ValueError, 'Repeated JSON field'):
            shards.verify(self.out, self.result)

    def seal(self, path, engine, rows, folder, workers=6):
        meta = dict(version=1, engine=engine, inputs=shards.digest(path), workers=workers, tiles=1,
                    method='default')
        save(folder / 'checkpoint.json', [meta])
        prefix = hashlib.sha256(shards.encode(meta)).digest()
        save(folder / 'predictions.jsonl',
             [dict(r, sha256=hashlib.sha256(prefix + shards.encode(r)).hexdigest()) for r in rows])

    def test_checkpointed_results(self):
        self.split()
        self.fill()
        with self.assertRaisesRegex(ValueError, 'implementation'):
            shards.verify(self.out, self.result, engine='a'*64)
        for path in self.files():
            folder = self.result / path.stem
            rows = load(folder / 'predictions.jsonl')
            self.seal(path, 'a'*64, rows, folder)
        self.assertTrue(shards.verify(self.out, self.result, engine='a'*64)['engine_verified'])
        self.seal(path, 'b'*64, rows, folder)
        with self.assertRaisesRegex(ValueError, 'Mixed checkpoint'):
            shards.verify(self.out, self.result)
        self.seal(path, 'a'*64, rows, folder)
        data = folder / 'predictions.jsonl'
        altered = load(data)
        altered[0]['energy_Ha'] += .001
        save(data, altered)
        with self.assertRaisesRegex(ValueError, 'Damaged'):
            shards.verify(self.out, self.result)
        self.seal(self.files()[0], 'a'*64, rows, folder)
        with self.assertRaisesRegex(ValueError, 'Checkpoint mismatch'):
            shards.verify(self.out, self.result)

    def test_extra_shard(self):
        self.split()
        self.fill()
        stale = self.result / 'w000002-r000000'
        stale.mkdir()
        previous = self.result / self.files()[0].stem / 'predictions.jsonl'
        (stale / 'predictions.jsonl').write_bytes(previous.read_bytes())
        with self.assertRaisesRegex(ValueError, 'Unexpected result directory'):
            shards.verify(self.out, self.result)

    def test_declared_recovery_layout(self):
        self.split()
        self.fill()
        root = self.root / 'attempts'
        opts = dict(inputs=self.src, recoveries=root)
        with self.assertRaises(ValueError):
            shards.verify(self.out, self.result, **opts)
        root.mkdir()
        self.assertEqual(shards.verify(self.out, self.result, **opts)['recovered_shards'], 0)
        for name in ('w000000-r999999', 'w0-r1', 'w000000-r000000.old', 'w000000-r00000'):
            for tree in (self.result, root):
                with self.subTest(name=name, tree=tree):
                    entry = tree / name
                    entry.mkdir()
                    with self.assertRaises(ValueError):
                        shards.verify(self.out, self.result, **opts)
                    entry.rmdir()
        for name in (self.files()[0].stem, 'retry.jsonl'):
            entry = root / name
            entry.touch()
            with self.assertRaises(ValueError):
                shards.verify(self.out, self.result, **opts)
            entry.unlink()
        # Numbered attempts and a direct result cannot coexist for one shard.
        (root / self.files()[0].stem).mkdir()
        with self.assertRaisesRegex(ValueError, 'Mixed raw'):
            shards.verify(self.out, self.result, **opts)

    def test_join_worker_metadata(self):
        import recovery
        save(self.src, [geom(2 + 9*i) for i in range(4)])
        shards.split(self.src, self.out, 1, workers=6)
        source, = self.files()
        a, b, c, d = load(source)
        self.assertTrue(all(shards.bucket(g, 6, False)[0] == 6 for g in (a, b, c, d)))
        retry = self.root / 'retry.jsonl'
        save(retry, [b, c, d])
        root = self.root / 'attempts'
        one = root / source.stem / '1'
        two = one.with_name('2')
        folder = self.result / source.stem
        for path in (one, two, folder):
            path.mkdir(parents=True)
        joined = folder / 'predictions.jsonl'
        expected = 'a' * 64
        opts = dict(inputs=self.src, recoveries=root, engine=expected)

        def item(g, i, k):
            return dict(pred(g), start=float(i), end=i+1., seconds=.5, tile=0,
                        worker=0, cycles=3, limit=k)

        failed = dict(item(b, 1, 6), converged=False, cycles=0)
        del failed['energy_Ha'], failed['gradient_Ha_Bohr']
        # The failed SCF must still obey the first attempt's worker limits.
        # The retry lowers the cap, and its clock starts again at zero.
        def replay(first=failed, change=None, drop=None):
            self.seal(source, expected, [item(a, 0, 6), first], one)
            with (one / 'predictions.jsonl').open('ab') as fp:
                fp.write(b'{"id":')
            batch = [item(g, i, 2) for i, g in enumerate((b, c, d))]
            if change:
                batch[1].update(change)
            if drop:
                del batch[1][drop]
            self.seal(retry, expected, batch, two, workers=2)
            joined.unlink(missing_ok=True)
            recovery.recover(source, [one, two], joined, join=True)
            return shards.verify(self.out, self.result, **opts)

        self.assertEqual(replay()['recovered_shards'], 1)
        self.assertEqual([r['source_attempt'] for r in load(joined)], [1, 2, 2, 2])
        for bad in (dict(limit=1), dict(seconds=1.5), dict(start=.5), dict(seconds=0.)):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    replay(change=bad)
                with self.assertRaises(ValueError):
                    replay(first=dict(failed, **bad))
        with self.assertRaises(ValueError):
            replay(drop='seconds')
        stats = dict(attempted=3, converged=3, tiles=1, launched_workers=[2])
        save(two / 'summary.json', [stats])
        self.assertEqual(replay()['records'], 4)
        for bad in (dict(tiles=2), dict(launched_workers=[1]), dict(launched_workers=[3])):
            save(two / 'summary.json', [dict(stats, **bad)])
            with self.assertRaises(ValueError):
                replay()

    def test_join_replays_attempts(self):
        try:
            import recovery
            from test_recovery import simulate, geometry
        except ModuleNotFoundError:
            self.skipTest('Optional checkpoint support is absent')
        from functools import partial
        from types import SimpleNamespace
        import pool
        data = [geometry(i) for i in range(8)]
        save(self.src, data)
        shards.split(self.src, self.out, 1, window=4, workers=1)
        original, complete = self.files()
        attempts = self.root / 'attempts'
        chain = attempts / original.stem
        chain.mkdir(parents=True)
        folder = self.result / original.stem
        folder.mkdir(parents=True)
        args = SimpleNamespace(workers=1, tiles=1, grid_response=False, checkpoint=True, window=4,
                               inputs=original, output=chain / '1')
        expected = 'f'*64
        paths = [chain / '1', chain / '2']
        joined = folder / 'predictions.jsonl'
        with (patch.object(pool, 'dimensions', return_value=(1, 1)),
              patch.object(recovery, 'implementation', return_value=expected)):
            with self.assertRaisesRegex(RuntimeError, 'Lost tile'):
                pool.run(args, worker=partial(simulate, crash='second'))
            args.inputs = self.root / 'pending'
            args.output = paths[1]
            info = recovery.recover(original, paths[:1], args.inputs, join=False)
            self.assertEqual(info['missing'], 3)
            self.assertFalse(pool.run(args, worker=simulate))
            recovery.recover(original, paths, joined, join=True)
            args.inputs = complete
            args.output = self.result / complete.stem
            self.assertFalse(pool.run(args, worker=simulate))
        with self.assertRaisesRegex(ValueError, 'No completed'):
            shards.verify(self.out, self.result)
        opts = dict(inputs=self.src, engine=expected, recoveries=attempts)
        result = shards.verify(self.out, self.result, **opts)
        self.assertEqual(result['recovered_shards'], 1)
        self.assertEqual(result['records'], 8)
        rows = load(joined)
        save(joined, [dict(rows[0], energy_Ha=-1.1)] + rows[1:])
        with self.assertRaisesRegex(ValueError, 'Invalid joined'):
            shards.verify(self.out, self.result, **opts)
        save(joined, rows)
        data = paths[1] / 'predictions.jsonl'
        damaged = load(data)
        damaged[0]['gradient_Ha_Bohr'][0][0] += 1.e-7
        save(data, damaged)
        with self.assertRaisesRegex(ValueError, 'Damaged'):
            shards.verify(self.out, self.result, **opts)


    def test_grid_response(self):
        self.split(grid_response=True)
        self.fill('grid')
        self.assertTrue(shards.verify(self.out, self.result)['predictions'])

    def test_balancing_with_multiple_batches(self):
        data = [(1000000000+i**3, 3, i) for i in range(8251)]
        assigned = list(shards.assign(iter(data), len(data), 31))
        self.assertEqual(sorted(z[2] for r,z in assigned), list(range(len(data))))
        counts = list(Counter(r for r,z in assigned).values())
        self.assertLessEqual(max(counts)-min(counts), 1)
        loads = Counter()
        for r, (w, _, _) in assigned:
            loads[r] += w
        self.assertLessEqual(max(loads.values()) - min(loads.values()), max(w for w, _, _ in data))


if __name__ == '__main__':
    unittest.main()
