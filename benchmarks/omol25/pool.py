# Licensed under the Apache License, Version 2.0.
"""Run an independent shard of geometry records on one Aurora node.

Every frame is independent. Within a tile, all workers leave a more
memory-intensive class before additional workers start the next class.
The scheduler only uses elements, dimensions, charge and spin to order jobs.
"""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache, partial
import gc
from itertools import islice
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import time

from packing import FIRST_CORE


@lru_cache(None)
def dimensions(z):
    from pyscf import gto
    sym = gto.mole._std_symbol(z)

    def size(basis):
        shells = gto.basis.load(basis, sym)
        return sum((2 * shell[0] + 1) * (len(shell[-1]) - 1) for shell in shells)

    return size('def2-tzvpd'), size('def2-universal-jkfit')


def bucket(g, cap, grid_response=False):
    """Return the per-tile concurrency limit and an approximate sorting cost."""
    # Compare the main orbital, auxiliary and occupied-space dimensions
    # with those of the certified packing fixtures. UKS retains both spin channels
    # and response calculations can retain FP64 factors throughout SCF.
    z = g['numbers']
    nao, naux = map(sum, zip(*(dimensions(i) for i in z)))
    workers = 1
    unrestricted = g['multiplicity'] > 1 or g.get('unrestricted_singlet', False)
    ne = sum(z) - g['charge']
    small = (len(z) <= 21 and nao <= 428 and naux <= 846 and max(z) <= 28
             and ne + g['multiplicity'] - 1 <= 72)
    if grid_response:
        if small:
            workers = min(2, cap)
    elif unrestricted:
        if small:
            workers = min(3, cap)
    elif max(z) <= 18:
        for copies, limit in ((1, 6), (2, 4), (3, 2)):
            if (len(z) <= 21 * copies and nao <= 428 * copies and
                    naux <= 846 * copies and ne <= 72 * copies):
                workers = min(limit, cap)
                break
    weight = (nao**2 * naux + 10**7) * (4 if unrestricted else 1)
    return workers, weight


def plan(rows, cap, grid_response=False):
    """Sort high-cost jobs first within each group, breaking ties by input order."""
    from labels import geometry

    levels = defaultdict(list)
    for idx, row in enumerate(rows):
        g = geometry(row)
        if g.keys() != row.keys():
            raise ValueError('Remove targets with labels.py prepare')
        k, cost = bucket(g, cap, grid_response)
        levels[k].append((cost, -idx, g))
    for queue in levels.values():
        queue.sort()
    return dict(sorted(levels.items()))


def perform(pipe, tile, limit, grid_response=False):
    # Spawn imports only stdlib before pinning threads. Each process owns
    # one in-order queue for its entire lifetime.
    first = FIRST_CORE[tile]
    os.sched_setaffinity(0, range(first, first + 8))
    threads = str(8 // limit)
    os.environ.update(ZE_AFFINITY_MASK=str(tile), ONEAPI_DEVICE_SELECTOR='level_zero:0',
                      OMP_NUM_THREADS=threads, OPENBLAS_NUM_THREADS='1',
                      MKL_NUM_THREADS=threads, TBB_NUM_THREADS=threads)

    from gpu4pyscf.lib import multi_gpu
    import cupy as cp
    from labels import prediction
    if multi_gpu.num_devices != 1:
        raise RuntimeError('Each process must see exactly one tile')
    pipe.send('ready')
    while True:
        g = pipe.recv()
        if g is None:
            return
        if g == 'release':
            gc.collect()
            cp.cuda.get_current_stream().synchronize()
            cp.get_default_memory_pool().free_all_blocks()
            pipe.send('released')
            continue
        begin = time.perf_counter()
        result = prediction(g, grid_response=grid_response)
        result.update(start=begin, end=time.perf_counter())
        pipe.send(result)


def dispatch(windows, pipes, timeout, *, grid_response=False):
    """Keep tiles busy across windows, draining each tile before a class change."""
    from labels import method, values
    # Every active worker owns exactly one outstanding request. A tile
    # can advance independently once all its workers release their arrays.
    requests = {}
    running = Counter()
    levels = {}
    waiting = 0
    windows = iter(windows)

    def refill():
        # Advance after the last input is assigned. Results in flight
        # still carry their original geometry and memory class.
        nonlocal levels, waiting
        if not waiting:
            levels = next(windows, {})
            waiting = sum(len(queue) for queue in levels.values())

    def send(tile, rank, k, g):
        nonlocal waiting
        if g != 'release':
            waiting -= 1
        p = pipes[tile][rank]
        p.send(g)
        requests[p] = tile, rank, k, g
        running[tile] += 1

    def advance(tile):
        refill()
        for k, queue in levels.items():
            if queue:
                for rank in range(k):
                    refill()
                    if not levels.get(k):
                        break
                    send(tile, rank, k, levels[k].pop()[2])
                break

    for tile in range(len(pipes)):
        advance(tile)
    while requests:
        finished = wait(requests, timeout=timeout)
        if not finished:
            raise TimeoutError('No progress from the worker pool')
        for p in finished:
            tile, rank, k, g = requests.pop(p)
            running[tile] -= 1
            try:
                item = p.recv()
            except (EOFError, ConnectionError) as error:
                name = 'release' if g == 'release' else g['id']
                raise RuntimeError(f'Lost tile {tile} worker {rank} during {name}') from error
            if g == 'release':
                if item != 'released':
                    raise ValueError('Expected release acknowledgement')
                if not running[tile]:
                    advance(tile)
                continue
            if item['id'] != g['id'] or item['method'] != method(False, grid_response):
                raise ValueError('Unexpected result')
            values(g, item)  # Check exact geometry identity and finite values.
            item.update(tile=tile, worker=rank, limit=k)
            yield item
            refill()
            if levels.get(k):
                send(tile, rank, k, levels[k].pop()[2])
            elif not running[tile]:
                for other in range(k):
                    send(tile, other, k, 'release')


def run(args, worker=perform):
    start = time.perf_counter()
    from labels import emit, records
    grid_response = getattr(args, 'grid_response', False)
    if grid_response:
        worker = partial(worker, grid_response=True)
    rows = records([args.inputs])
    expected = 0

    def windows(levels):
        nonlocal expected
        while levels:
            expected += sum(map(len, levels.values()))
            yield levels
            levels = plan(islice(rows, args.window), args.workers, grid_response)

    # Validate the first window before creating files or spawning workers.
    batches = windows(plan(islice(rows, args.window), args.workers, grid_response))
    args.output.mkdir()
    ctx = mp.get_context('spawn')
    limits = Counter()
    first = float('inf')
    last = -float('inf')
    passed = 0
    jobs = []
    pipes = [[] for _ in range(args.tiles)]
    try:
        for rank in range(args.workers):
            for tile, group in enumerate(pipes):
                master, child = ctx.Pipe()
                proc = ctx.Process(target=worker, args=(child, tile, args.workers))
                proc.start()
                child.close()
                jobs.append(proc)
                group.append(master)
                time.sleep(.04)
        for group in pipes:
            for p in group:
                if not p.poll(600) or p.recv() != 'ready':
                    raise RuntimeError('Worker startup failed')
        with (args.output / 'predictions.jsonl').open('x') as fp:
            for item in dispatch(batches, pipes, 3600, grid_response=grid_response):
                passed += int(item['converged'])
                limits[item['limit']] += 1
                first = min(first, item['start'])
                last = max(last, item['end'])
                emit(fp, item)
            if expected != sum(limits.values()):
                raise ValueError('Incomplete input')
        for group in pipes:
            for p in group:
                p.send(None)
        for proc in jobs:
            proc.join(timeout=120)
            if proc.exitcode != 0:
                raise RuntimeError(f'Worker exit status {proc.exitcode}')
    finally:
        for p in jobs:
            if p.is_alive():
                p.terminate()
        for p in jobs:
            p.join(timeout=10)
            if p.is_alive():
                p.kill()
                p.join()
        for group in pipes:
            for conn in group:
                conn.close()
    elapsed = time.perf_counter() - start
    wall = last - first
    if not 0 < wall <= elapsed:
        raise ValueError('Invalid timing interval')
    count = sum(limits.values())
    stats = dict(attempted=count, converged=passed, by_worker_limit=limits,
                 tiles=args.tiles, end_to_end_s=elapsed, evaluation_wall_s=wall,
                 end_to_end_converged_per_hour=3600*passed/elapsed,
                 evaluation_converged_per_hour=3600*passed/wall)
    with (args.output / 'summary.json').open('x') as fp:
        emit(fp, stats)
    print(json.dumps(stats, allow_nan=False), flush=True)
    return passed != count


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--grid-response', action='store_true',
                   help='Include motion of integration grids in analytical forces')
    p.add_argument('--tiles', type=int, choices=range(1, 13), default=12)
    p.add_argument('--workers', type=int, choices=(1, 2, 3, 4, 6), default=1,
                   help='Maximum concurrent processes per tile')
    p.add_argument('--window', type=int, default=4096,
                   help='Number of successive inputs to schedule together')
    args = p.parse_args()
    if args.window < 1:
        p.error('Expected a positive input window')
    raise SystemExit(run(args))
