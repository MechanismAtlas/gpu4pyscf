# Licensed under the Apache License, Version 2.0.
"""Recover interrupted geometry shards without treating prior work as a new run.

A worker writes one newline-terminated result per attempted geometry.
Retry files contain only inputs. Join results offline in original input
order, retaining metadata about which attempt supplied each result.
"""

import argparse
from contextlib import ExitStack
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
from pathlib import Path
import sys
import tempfile

from labels import geometry, method, scalar, values


def parse(data):
    def fields(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError('Repeated JSON field')
        return obj

    def invalid(number):
        raise ValueError(f'Non-finite JSON number {number}')

    return json.loads(data, object_pairs_hook=fields, parse_constant=invalid)


def geometries(inputs, sha):
    seen = set()
    with inputs.open('rb') as fp:
        for line in fp:
            sha.update(line)
            row = parse(line)
            key = row.get('id') if isinstance(row, dict) else None
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError('Invalid or repeated input id')
            seen.add(key)
            xyz = row.get('positions_A')
            if (not {'numbers', 'charge', 'multiplicity'} <= row.keys() or not isinstance(xyz, list)
                    or any(not isinstance(x, list) or any(type(v) not in (int, float) for v in x)
                           for x in xyz)):
                raise ValueError('Incomplete geometry or invalid coordinates')
            g = geometry(row)
            if g.keys() != row.keys():
                raise ValueError('Use geometry-only input')
            yield g
    if not seen:
        raise ValueError('Empty input')


def encoded(row):
    return (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False)
            + '\n').encode('utf8')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as fp:
        for block in iter(lambda: fp.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def implementation():
    """Identify the loaded package tree without initializing a device."""
    spec = importlib.util.find_spec('gpu4pyscf')
    if spec is None or not spec.origin:
        raise RuntimeError('Cannot locate gpu4pyscf')
    root = Path(spec.origin).parent
    h = hashlib.sha256()
    h.update(encoded(list(sys.version_info[:3])))
    for name in ('pyscf', 'numpy', 'dpnp', 'scipy'):
        h.update(encoded([name, importlib.metadata.version(name)]))
    for name in ('labels.py', 'pool.py', 'recovery.py'):
        h.update(encoded([name, digest(Path(__file__).with_name(name))]))
    for path in sorted(root.rglob('*')):
        if (path.suffix == '.py' or '.so' in path.suffixes) and path.is_file():
            h.update(encoded([str(path.relative_to(root)), digest(path)]))
    return h.hexdigest()


def checkpoint(args):
    meta = dict(version=1, engine=implementation(), inputs=digest(args.inputs),
                method=method(False, getattr(args, 'grid_response', False)),
                workers=args.workers, tiles=args.tiles)
    tmp = args.output / 'checkpoint.tmp'
    tmp.write_bytes(encoded(meta))
    tmp.replace(args.output / 'checkpoint.json')
    return hashlib.sha256(encoded(meta)).digest()


def seal(prefix, row):
    return hashlib.sha256(prefix + encoded(row)).hexdigest()


class Attempt:
    """Index byte offsets by ID. Keep gradient arrays on disk."""

    def __init__(self, stack, path):
        self.meta = parse((path / 'checkpoint.json').read_bytes())
        if (not isinstance(self.meta, dict)
                or self.meta.keys() != {'version', 'engine', 'method', 'inputs', 'workers', 'tiles'}
                or any(type(self.meta[k]) is not int for k in ('version', 'workers', 'tiles'))
                or any(not isinstance(self.meta[k], str)
                       or not re.fullmatch(r'[0-9a-f]{64}', self.meta[k])
                       for k in ('inputs', 'engine'))
                or self.meta['version'] != 1 or self.meta['method'] not in ('default', 'grid')
                or not 1 <= self.meta['tiles'] <= 12 or self.meta['workers'] not in (1, 2, 3, 4, 6)):
            raise ValueError(f'Invalid checkpoint in {path}')
        self.prefix = hashlib.sha256(encoded(self.meta)).digest()
        self.offsets = {}
        self.requested = 0
        self.accepted = 0
        self.incomplete = False
        self.pending = hashlib.sha256()
        data = path / 'predictions.jsonl'
        summary = path / 'summary.json'
        if data.exists():
            self.fp = stack.enter_context(data.open('rb'))
            while True:
                pos = self.fp.tell()
                line = self.fp.readline()
                if not line:
                    break
                if not line.endswith(b'\n'):
                    # Only the last uncommitted line of a failed run can be incomplete.
                    self.incomplete = True
                    break
                item = parse(line)
                key = item.get('id') if isinstance(item, dict) else None
                if not isinstance(key, str) or not key.strip() or key in self.offsets:
                    raise ValueError(f'Invalid or repeated id in {path}')
                self.offsets[key] = pos
        self.saved = len(self.offsets)
        self.summary = None
        if summary.exists():
            self.summary = parse(summary.read_bytes())
            if (not isinstance(self.summary, dict) or
                    any(type(self.summary.get(k)) is not int for k in ('attempted', 'converged'))):
                raise ValueError(f'Invalid summary in {path}')

    def result(self, g):
        self.requested += 1
        offset = self.offsets.pop(g['id'], None)
        if offset is None:
            return None
        self.fp.seek(offset)
        row = parse(self.fp.readline())
        checksum = row.pop('sha256', None)
        if checksum != seal(self.prefix, row):
            raise ValueError(f"Damaged prediction for {g['id']}")
        required = {'id', 'method', 'geometry_sha256', 'converged', 'tile',
                    'worker', 'limit', 'cycles', 'start', 'end'}
        if (not required <= row.keys() or 'source_attempt' in row
                or row['id'] != g['id'] or row['method'] != self.meta['method']
                or any(type(row[k]) is not int for k in ('tile', 'worker', 'limit', 'cycles'))
                or not 0 <= row['tile'] < self.meta['tiles']
                or not 0 <= row['worker'] < row['limit'] <= self.meta['workers']
                or row['limit'] not in (1, 2, 3, 4, 6) or row['cycles'] < 0
                or not 0 <= scalar(row['start']) < scalar(row['end'])):
            raise ValueError(f"Invalid prediction metadata for {g['id']}")
        if row['converged']:
            grad = row.get('gradient_Ha_Bohr')
            if ('energy_Ha' not in row or not isinstance(grad, list)
                    or any(not isinstance(x, list) or any(type(v) not in (int, float) for v in x)
                           for x in grad)):
                raise ValueError(f"Invalid or missing energy or gradient for {g['id']}")
        if values(g, row) is None:
            return None
        if not row['cycles']:
            raise ValueError('Converged result has no SCF cycles')
        self.accepted += 1
        return row

    def check(self, expected):
        if self.offsets:
            raise ValueError('Unexpected ID or repeated successful result')
        if self.meta['inputs'] != expected:
            raise ValueError('Input file, order or retry sequence changed')
        if self.summary is not None and (
                self.incomplete or self.saved != self.requested or
                self.summary['attempted'] != self.requested or
                self.summary['converged'] != self.accepted):
            raise ValueError('Summary disagrees with the saved results')


def recover(inputs, runs, output, *, join):
    """Write missing geometry records or a complete set of predictions."""
    count = missing = 0
    with ExitStack() as stack:
        attempts = [Attempt(stack, path) for path in runs]
        if len({path.resolve() for path in runs}) != len(attempts):
            raise ValueError('Repeated attempt directory')
        if len({(a.meta['engine'], a.meta['method']) for a in attempts}) != 1:
            raise ValueError('Require one implementation and method')
        source = hashlib.sha256()
        tmp = stack.enter_context(tempfile.NamedTemporaryFile(dir=output.parent))
        for g in geometries(inputs, source):
            count += 1
            for i, attempt in enumerate(attempts):
                if i:
                    attempt.pending.update(encoded(g))
                item = attempt.result(g)
                if item is not None:
                    if join:
                        item['source_attempt'] = i + 1
                        tmp.write(encoded(item))
                    break
            else:
                missing += 1
                if not join:
                    tmp.write(encoded(g))
        for i, attempt in enumerate(attempts):
            attempt.check(attempt.pending.hexdigest() if i else source.hexdigest())
        if join and missing:
            raise ValueError(f'Missing {missing} converged predictions')
        # Publish only a validated file, never overwriting an existing path.
        tmp.flush()
        os.link(tmp.name, output)
    return dict(inputs=count, missing=missing, engine=attempts[0].meta['engine'],
                method=attempts[0].meta['method'], source_sha256=source.hexdigest(),
                workers=[a.meta['workers'] for a in attempts], accepted=[a.accepted for a in attempts],
                incomplete_tails=[i+1 for i, a in enumerate(attempts) if a.incomplete])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('pending', 'join'))
    parser.add_argument('inputs', type=Path, help='Original geometry-only file')
    parser.add_argument('output', type=Path, help='New JSONL file')
    parser.add_argument('runs', type=Path, nargs='+', help='Stopped attempt directories in order')
    args = parser.parse_args()
    print(json.dumps(recover(args.inputs, args.runs, args.output, join=args.mode == 'join')))
