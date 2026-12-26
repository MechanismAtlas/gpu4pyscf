# Licensed under the Apache License, Version 2.0.
"""Split geometry-only inputs into balanced, independently restartable node shards."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
from itertools import islice
import json
from math import isclose
import os
import re
from pathlib import Path
import sqlite3
import tempfile

from labels import fingerprint, geometry, method, scalar, values
from pool import bucket


def encode(row):
    return (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False)
            + '\n').encode()


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as fp:
        for block in iter(lambda: fp.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fields(items):
    row = dict(items)
    if len(row) != len(items):
        raise ValueError('Repeated JSON field')
    return row


def invalid(number):
    raise ValueError(f'Non-finite JSON number {number}')


def parse(line):
    return json.loads(line, object_pairs_hook=fields, parse_constant=invalid)


def publish(src, dst, resume):
    try:
        os.link(src, dst)
    except FileExistsError:
        if not resume or dst.is_symlink() or digest(src) != digest(dst):
            raise


@contextmanager
def identities(scratch, distinct):
    # The temporary database has one writer and is discarded every run.
    # Keep the exact input ID on disk instead of retaining all IDs in RAM.
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        db = sqlite3.connect(Path(tmp) / 'seen.db')
        try:
            db.execute('PRAGMA cache_size = -32768')
            db.execute('PRAGMA journal_mode = OFF')
            db.execute('CREATE TABLE ids (id TEXT PRIMARY KEY) WITHOUT ROWID')
            if distinct:
                db.execute('CREATE TABLE geometries (key BLOB PRIMARY KEY) WITHOUT ROWID')

            def check(g):
                uid = g['id']
                if not isinstance(uid, str) or not uid.strip():
                    raise ValueError('Invalid input ID')
                try:
                    db.execute('INSERT INTO ids VALUES (?)', (uid,))
                    if distinct:
                        body = {k: v for k, v in g.items() if k != 'id'}
                        if not body.get('unrestricted_singlet'):
                            body.pop('unrestricted_singlet', None)
                        # A signed zero carries no geometric distinction.
                        body['positions_A'] = [[v or 0. for v in xyz] for xyz in g['positions_A']]
                        db.execute('INSERT INTO geometries VALUES (?)',
                                   (bytes.fromhex(fingerprint(body)),))
                except sqlite3.IntegrityError as error:
                    raise ValueError(f'Repeated identity for {uid}') from error
            yield check
        finally:
            db.close()


def classify(line, plan, check):
    row = parse(line)
    if not isinstance(row, dict) or not {'id', 'numbers', 'charge', 'multiplicity',
                                         'positions_A'} <= row.keys():
        raise ValueError('Incomplete input')
    xyz = row['positions_A']
    if (not isinstance(xyz, list) or any(not isinstance(x, list)
            or any(type(v) not in (int, float) for v in x) for x in xyz)):
        raise ValueError('Expected numeric coordinates')
    g = geometry(row)
    if row.keys() != g.keys():
        raise ValueError('Use geometry-only inputs from labels.py prepare')
    check(g)
    k, cost = bucket(g, plan['workers'], plan['grid_response'])
    # Version 1 records this cost in the manifest. Keep its rank assignment
    # reproducible when the node-local pool changes its worker estimates.
    return g, k, cost + 300_000_000


def source(inputs, plan, check):
    h = hashlib.sha256()
    with inputs.open('rb') as fp:
        for line in fp:
            h.update(line)
            g, limit, cost = classify(line, plan, check)
            yield cost, limit, encode(g)
    if h.hexdigest() != plan['source_sha256']:
        raise ValueError('Input changed during sharding')


def assign(rows, count, ranks):
    """Greedy batches with at most one assignment per rank in each round."""
    loads = [0] * ranks
    while count:
        size = min(count, max(1, 4096 // ranks) * ranks)
        batch = list(islice(rows, size))
        if len(batch) != size:
            raise ValueError('Input truncated during sharding')
        batch.sort(key=lambda item: -item[0])
        for j in range(0, size, ranks):
            order = sorted(range(ranks), key=loads.__getitem__)
            for rank, item in zip(order, batch[j:j+ranks]):
                loads[rank] += item[0]
                yield rank, item
        count -= size


def shard_name(wave, rank):
    return f'w{wave:06d}-r{rank:06d}'


def wave_files(rows, count, plan, wave, directory, tmp, resume):
    ranks = min(count, plan['ranks'])
    paths = [tmp / (shard_name(wave, r) + '.jsonl') for r in range(ranks)]
    buffers = [bytearray() for _ in paths]
    classes = [Counter() for _ in paths]
    loads = [0] * ranks
    chunk = min(1 << 20, (64 << 20) // ranks)

    def flush(rank):
        if buffers[rank]:
            with paths[rank].open('ab') as fp:
                fp.write(buffers[rank])
            buffers[rank].clear()

    for rank, (cost, limit, line) in assign(rows, count, ranks):
        classes[rank][str(limit)] += 1
        loads[rank] += cost
        buffers[rank].extend(line)
        if len(buffers[rank]) >= chunk:
            flush(rank)
    for rank, path in enumerate(paths):
        flush(rank)
        records = sum(classes[rank].values())
        if not 0 < records <= plan['window']:
            raise ValueError('Invalid shard size')
        row = dict(wave=wave, rank=rank, name=path.stem, count=records, cost=loads[rank],
                   limits=dict(classes[rank]), sha256=digest(path))
        publish(path, directory / path.name, resume)
        path.unlink()
        yield row


def split(inputs, directory, ranks, window=4096, workers=6, grid_response=False,
          distinct=False, resume=False, scratch=None):
    if (any(type(i) is not int for i in (ranks, window, workers))
            or ranks < 1 or window < 1 or workers not in (1, 2, 3, 4, 6)
            or type(grid_response) is not bool or type(distinct) is not bool):
        raise ValueError('Require positive ranks and window, and a valid worker limit')
    h = hashlib.sha256()
    count = 0
    with inputs.open('rb') as fp:
        for line in fp:
            h.update(line)
            count += 1
    if not count:
        raise ValueError('Empty input')
    ranks = min(ranks, count)
    waves = (count + ranks*window - 1) // (ranks*window)
    plan = dict(version=1, source_sha256=h.hexdigest(), records=count, ranks=ranks,
                waves=waves, window=window, workers=workers,
                grid_response=grid_response, distinct=distinct)
    directory.mkdir(exist_ok=resume)
    with tempfile.TemporaryDirectory(dir=directory) as stage, identities(scratch, distinct) as check:
        tmp = Path(stage)
        stamp = tmp / 'plan.json'
        stamp.write_bytes(encode(plan))
        publish(stamp, directory / stamp.name, resume)
        rows = source(inputs, plan, check)
        index = tmp / 'manifest.jsonl'
        with index.open('xb') as fp:
            for wave in range(waves):
                batch = count // waves + int(wave < count % waves)
                for row in wave_files(rows, batch, plan, wave, directory, tmp, resume):
                    fp.write(encode(row))
            if next(rows, None) is not None:
                raise ValueError('Input grew during sharding')
        # A manifest is the signal that all original records have been checked.
        publish(index, directory / index.name, resume)
    return dict(plan, manifest_sha256=digest(directory / 'manifest.jsonl'))


def completed(folder, count, counts, workers):
    path = folder / 'summary.json'
    if not path.is_file():
        raise ValueError(f'No completed pool run in {folder}')
    stats = parse(path.read_bytes())
    if (not isinstance(stats, dict)
            or any(type(stats.get(k)) is not int for k in ('attempted', 'converged', 'tiles'))
            or stats['attempted'] != count or stats['converged'] != count
            or not 1 <= stats['tiles'] <= 12 or stats.get('by_worker_limit') != counts
            or any(type(v) is not int for v in stats['by_worker_limit'].values())):
        raise ValueError(f'Invalid pool summary in {folder}')
    return stats, worker_caps(folder, stats, workers)


def worker_caps(folder, stats, workers):
    caps = stats.get('launched_workers', [workers] * stats['tiles'])
    if (not isinstance(caps, list) or len(caps) != stats['tiles']
            or any(type(k) is not int or k not in (1, 2, 3, 4, 6) or k > workers for k in caps)):
        raise ValueError(f'Invalid worker counts in {folder}')
    return caps


def worker_interval(folder, row, limit, caps, events):
    start = scalar(row.get('start'))
    end = scalar(row.get('end'))
    if (any(type(row.get(k)) is not int for k in ('worker', 'tile', 'cycles', 'limit'))
            or not 0 <= row['tile'] < len(caps)
            or row['cycles'] < 0 or (row['converged'] and row['cycles'] == 0)
            or row['limit'] != limit
            or not 0 <= row['worker'] < limit <= caps[row['tile']]
            or not 0 <= start < end or not 0 < scalar(row.get('seconds')) <= end-start):
        raise ValueError(f"Invalid worker data for {row.get('id')} in {folder}")
    events[row['tile']].extend([(start, 1, row['worker'], limit),
                                (end, -1, row['worker'], limit)])


def check_intervals(folder, events):
    # End events sort before new starts at the same timestamp.
    for sequence in events.values():
        active = set()
        for _, delta, worker, k in sorted(sequence):
            if delta == -1:
                active.remove((worker, k))
            elif (worker, k) in active or any(other != k for _, other in active):
                raise ValueError(f'Overlapping work or memory classes in {folder}')
            else:
                active.add((worker, k))


def timing(folder, stats, events, count):
    check_intervals(folder, events)
    wall = (max(e[0] for seq in events.values() for e in seq)
            - min(e[0] for seq in events.values() for e in seq))
    total = scalar(stats.get('end_to_end_s'))
    if (not 0 < wall <= total or wall != scalar(stats.get('evaluation_wall_s'))
            or not isclose(3600*count/wall, scalar(stats.get('evaluation_converged_per_hour')))
            or not isclose(3600*count/total, scalar(stats.get('end_to_end_converged_per_hour')))):
        raise ValueError(f'Inconsistent elapsed time in {folder}')
    if 'setup_s' in stats or 'teardown_s' in stats:
        start = scalar(stats.get('setup_s'))
        end = scalar(stats.get('teardown_s'))
        if min(start, end) < 0 or not isclose(wall + start + end, total, abs_tol=1.e-7):
            raise ValueError(f'Inconsistent setup or teardown time in {folder}')


def attempt_intervals(folder, limits, workers):
    # recover() checked the seals and retry sequence. Recheck the scheduling
    # of each attempt separately, including SCF failures that were retried.
    meta = parse((folder / 'checkpoint.json').read_bytes())
    stats = folder / 'summary.json'
    caps = [workers] * meta['tiles']
    if stats.exists():
        summary = parse(stats.read_bytes())
        if type(summary.get('tiles')) is not int or summary['tiles'] != meta['tiles']:
            raise ValueError(f'Invalid attempt tile count in {folder}')
        caps = worker_caps(folder, summary, workers)
    path = folder / 'predictions.jsonl'
    if not path.exists():
        return  # Interrupted before the pool could write its first record.
    events = defaultdict(list)
    with path.open('rb') as fp:
        for line in fp:
            if not line.endswith(b'\n'):
                break  # recover() permits one torn final line in a stopped run.
            row = parse(line)
            # A retry may lower its worker cap without changing the geometry.
            limit = min(workers, limits[row['id']])
            worker_interval(folder, row, limit, caps, events)
    check_intervals(folder, events)


def recovered(folder, runs, inputs, plan, sha, scratch, limits):
    # A joined file has no single elapsed time. Require the stopped attempts
    # themselves and compare every byte against a fresh offline reconstruction.
    from recovery import recover
    if (folder / 'checkpoint.json').exists() or (folder / 'summary.json').exists():
        raise ValueError(f'Mixed raw and recovered results in {folder}')
    attempts = [runs / str(i+1) for i in range(len(list(runs.iterdir())))]
    if not attempts or not all(p.is_dir() for p in attempts):
        raise ValueError(f'Expected numbered attempt directories in {runs}')
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        actual = Path(tmp) / 'joined.jsonl'
        info = recover(inputs, attempts, actual, join=True)
        if (info['method'] != method(False, plan['grid_response'])
                or info['source_sha256'] != sha or max(info['workers']) > plan['workers']
                or digest(actual) != digest(folder / 'predictions.jsonl')):
            raise ValueError(f'Invalid joined predictions in {folder}')
    for path, cap in zip(attempts, info['workers']):
        attempt_intervals(path, limits, cap)
    return info['engine']


def predictions(folder, batch, limits, plan, sha):
    expected = method(False, plan['grid_response'])
    counts = Counter(map(str, limits.values()))
    stats, caps = completed(folder, len(batch), counts, plan['workers'])
    checkpoint = folder / 'checkpoint.json'
    prefix = engine = None
    if checkpoint.exists():
        meta = parse(checkpoint.read_bytes())
        engine = meta.get('engine') if isinstance(meta, dict) else None
        want = dict(version=1, inputs=sha, method=expected, workers=plan['workers'],
                    tiles=stats['tiles'], engine=engine)
        if (not isinstance(engine, str) or not re.fullmatch('[0-9a-f]{64}', engine)
                or encode(meta) != encode(want)):
            raise ValueError(f'Checkpoint mismatch in {folder}')
        prefix = hashlib.sha256(encode(meta)).digest()
    seen = set()
    events = defaultdict(list)
    path = folder / 'predictions.jsonl'
    with path.open('rb') as fp:
        for line in fp:
            if not line.endswith(b'\n'):
                raise ValueError(f'Incomplete prediction in {path}')
            row = parse(line)
            uid = row.get('id') if isinstance(row, dict) else None
            if (not isinstance(uid, str) or uid not in batch or uid in seen
                    or row.get('method') != expected or 'source_attempt' in row):
                raise ValueError(f'Invalid prediction identity or method in {path}')
            if prefix is not None:
                checksum = row.pop('sha256', None)
                if checksum != hashlib.sha256(prefix + encode(row)).hexdigest():
                    raise ValueError(f'Damaged prediction for {uid}')
            elif 'sha256' in row:
                raise ValueError(f'Missing checkpoint in {folder}')
            grad = row.get('gradient_Ha_Bohr')
            if (row.get('converged') is not True or 'geometry_sha256' not in row
                    or 'energy_Ha' not in row or not isinstance(grad, list)
                    or any(not isinstance(x, list) or any(type(v) not in (int, float) for v in x)
                           for x in grad)):
                raise ValueError(f'Incomplete or invalid result for {uid}')
            values(batch[uid], row)
            worker_interval(folder, row, limits[uid], caps, events)
            seen.add(uid)
    if seen != batch.keys():
        raise ValueError(f'Incomplete predictions in {path}')
    timing(folder, stats, events, len(batch))
    return engine


def expected(inputs, plan):
    """Recreate the assignment from the original source using one digest per rank."""
    rows = source(inputs, plan, lambda g: None)
    n, waves, ranks = plan['records'], plan['waves'], plan['ranks']
    for wave in range(waves):
        count = n // waves + int(wave < n % waves)
        hashes = [hashlib.sha256() for _ in range(min(count, ranks))]
        for rank, (_, _, line) in assign(rows, count, len(hashes)):
            hashes[rank].update(line)
        for h in hashes:
            yield h.hexdigest()
    if next(rows, None) is not None:
        raise ValueError('Unexpected additional input')


def check_layout(root, plan, attempts=False):
    # Every entry declaring a recovery must name a planned shard. For a
    # results tree, also reject malformed names matched by a shard export.
    if not root.is_dir():
        raise ValueError(f'Expected a directory at {root}')
    entries = root.iterdir() if attempts else root.glob('w*-r*')
    for entry in entries:
        match = re.fullmatch(r'w([0-9]{6,})-r([0-9]{6,})', entry.name)
        if match and entry.is_dir():
            wave, rank = map(int, match.groups())
            n, waves = plan['records'], plan['waves']
            count = n // waves + int(wave < n % waves)
            if (wave < waves and rank < min(count, plan['ranks'])
                    and entry.name == shard_name(wave, rank)):
                continue
        kind = 'recovery' if attempts else 'result'
        raise ValueError(f'Unexpected {kind} directory {entry.name}')


def verify(directory, results=None, scratch=None, inputs=None, recoveries=None, engine=None):
    if (recoveries is not None or engine is not None) and results is None:
        raise ValueError('Recovery or engine check requires results')
    plan = parse((directory / 'plan.json').read_bytes())
    if (not isinstance(plan, dict)
            or any(type(plan.get(k)) is not int or plan[k] < 1
                   for k in ('version', 'records', 'ranks', 'window', 'waves', 'workers'))
            or any(type(plan.get(k)) is not bool for k in ('distinct', 'grid_response'))
            or plan['version'] != 1 or plan['workers'] not in (1, 2, 3, 4, 6)
            or plan['ranks'] > plan['records'] or not isinstance(plan.get('source_sha256'), str)
            or not re.fullmatch('[0-9a-f]{64}', plan['source_sha256'])
            or plan['waves'] != 1 + (plan['records']-1) // (plan['ranks']*plan['window'])):
        raise ValueError('Invalid plan')
    index = directory / 'manifest.jsonl'
    replay = expected(inputs, plan) if inputs is not None else None
    total = joined = 0
    implementations = set()
    if results is not None:
        check_layout(results, plan)
    if recoveries is not None:
        check_layout(recoveries, plan, attempts=True)
    with index.open('rb') as fp, identities(scratch, plan['distinct']) as check:
        for wave in range(plan['waves']):
            count = plan['records']//plan['waves'] + int(wave < plan['records']%plan['waves'])
            for rank in range(min(count, plan['ranks'])):
                name = shard_name(wave, rank)
                row = parse(next(fp, b'{}'))
                batch = {}
                limits = {}
                h = hashlib.sha256()
                cost = 0
                with (directory / (name + '.jsonl')).open('rb') as data:
                    for line in data:
                        h.update(line)
                        g, limit, weight = classify(line, plan, check)
                        limits[g['id']] = limit
                        cost += weight
                        batch[g['id']] = g
                        if len(batch) > plan['window']:
                            raise ValueError(f'Oversized shard {name}')
                want = dict(wave=wave, rank=rank, name=name, count=len(batch),
                            limits=Counter(map(str, limits.values())), cost=cost, sha256=h.hexdigest())
                if not batch or encode(row) != encode(want):
                    raise ValueError(f'Invalid manifest entry for {name}')
                if replay is not None and next(replay) != h.hexdigest():
                    raise ValueError(f'Shard differs from original input at {name}')
                if results is not None:
                    runs = recoveries / name if recoveries is not None else None
                    if runs is not None and runs.is_dir():
                        actual = recovered(results / name, runs, directory / (name + '.jsonl'),
                                           plan, h.hexdigest(), scratch, limits)
                        joined += 1
                    else:
                        actual = predictions(results / name, batch, limits, plan, h.hexdigest())
                    if engine is not None and actual != engine:
                        raise ValueError(f'Unexpected or missing implementation in {name}')
                    if actual is not None:
                        implementations.add(actual)
                        if len(implementations) > 1:
                            raise ValueError('Mixed checkpoint implementations')
                total += len(batch)
        if fp.read(1) or total != plan['records']:
            raise ValueError('Manifest size mismatch')
    if replay is not None and next(replay, None) is not None:
        raise ValueError('Source contains more shards than the manifest')
    return dict(records=total, predictions=results is not None, source=inputs is not None,
                recovered_shards=joined, engine_verified=engine is not None,
                manifest_sha256=digest(index))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest='command', required=True)
    new = cmd.add_parser('split')
    new.add_argument('inputs', type=Path)
    new.add_argument('directory', type=Path)
    new.add_argument('--ranks', type=int, required=True)
    new.add_argument('--window', type=int, default=4096)
    new.add_argument('--workers', type=int, choices=(1, 2, 3, 4, 6), default=6)
    new.add_argument('--grid-response', action='store_true')
    new.add_argument('--distinct', action='store_true',
                     help='Require unique ordered geometries and electronic states in addition to IDs')
    new.add_argument('--resume', action='store_true', help='Reuse only byte-identical files')
    valid = cmd.add_parser('verify')
    valid.add_argument('directory', type=Path)
    valid.add_argument('--inputs', type=Path, help='Replay assignment and verify the source digest')
    valid.add_argument('--results', type=Path, help='Look for NAME/predictions.jsonl for every shard')
    valid.add_argument('--recoveries', type=Path, help='Replay NAME/1, NAME/2, ... for joins')
    valid.add_argument('--engine', help='Require this checkpoint implementation SHA-256 on all shards')
    for action in (new, valid):
        action.add_argument('--scratch', type=Path, help='Parent for the temporary on-disk ID index')
    options = vars(parser.parse_args())
    run = split if options.pop('command') == 'split' else verify
    print(json.dumps(run(**options), sort_keys=True))
