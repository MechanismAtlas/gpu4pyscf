# Licensed under the Apache License, Version 2.0.
"""Run an independent shard of geometry records on one Aurora node.

Every frame is independent. A tile drains all its workers before a change
in memory class. A shard that fits in one window can specialize its tiles.
The scheduler only uses elements, dimensions, charge and spin to order jobs.
"""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache, partial
import gc
from itertools import chain, islice
import json
import math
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


def tile_limits(levels, tiles):
    """Right-size persistent worker counts for one complete shard.

    Give each memory class enough eligible tiles for its approximate
    share of the work. A tile capable of k workers can also consume the
    smaller classes after its unused processes have exited. Always round
    up, so even a single job in the largest class can be dispatched.
    """
    # Include the cost of setup, quadrature and gradients. Using the
    # integral tensor alone can leave too few tiles for a long queue of
    # smaller molecules. This estimate only sets initial worker counts.
    costs = {k: sum(w + 600_000_000 for w, _, _ in queue)
             for k, queue in levels.items() if queue}
    total = sum(costs.values())
    limits = [0] * tiles
    remaining = total
    for k in sorted(costs):
        count = (tiles * remaining + total - 1) // total
        limits[:count] = [k] * count
        remaining -= costs[k]
    # Spread the wider pools across sockets.
    slots = sorted(range(tiles), key=lambda t: t % 6)
    return [limit for _, limit in sorted(zip(slots, limits))]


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
    done = 0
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
        done += 1
        if limit > 1 and (done & 15) == 0:
            gc.collect()
        pipe.send(result)


def _check_request_timeout(seconds):
    if seconds is not None and not (math.isfinite(seconds) and seconds > 0):
        raise ValueError('Expected a finite positive request timeout')


def dispatch(windows, pipes, timeout, *, grid_response=False, jobs=None, whole=False,
             request_timeout=None):
    """Keep tiles busy across windows, draining each tile before a class change."""
    from labels import method, values
    # Every active worker owns exactly one outstanding request. A tile
    # can advance independently once all its workers release their arrays.
    requests = {}
    running = Counter()
    active = {}
    retiring = {}
    levels = {}
    waiting = 0
    windows = iter(windows)
    _check_request_timeout(request_timeout)

    # All deadlines use the same interval. Insertion order therefore
    # gives the nearest deadline, even when replies arrive out of order.
    deadlines = {}

    def watch(key):
        if request_timeout is not None:
            deadlines[key] = time.monotonic() + request_timeout

    def ready():
        keys = [*requests, *retiring]
        if not deadlines:
            return wait(keys, timeout=timeout), None
        first = next(iter(deadlines))
        remaining = max(0., deadlines[first] - time.monotonic())
        # Poll even at zero. A result may have arrived while we verified
        # a previous result or prepared the next input window.
        finished = wait(keys, timeout=min(timeout, remaining))
        error = None
        if first not in finished and (now := time.monotonic()) >= deadlines[first]:
            # A stalled tile can have multiple workers in flight. Capture
            # their exact requests before draining replies or closing pipes.
            outstanding = []
            for key, deadline in deadlines.items():
                if key in finished:
                    continue
                if key in retiring:
                    tile, rank, _, _ = retiring[key]
                    stage = 'exit'
                else:
                    tile, rank, _, stage = requests[key]
                age = request_timeout + (now - deadline)
                item = dict(tile=tile, worker=rank, seconds=round(age, 6))
                if isinstance(stage, str):
                    item['stage'] = stage
                else:
                    item['id'] = stage['id']
                outstanding.append(item)
            oldest = outstanding[0]
            name = oldest['id'] if 'id' in oldest else oldest['stage']
            error = TimeoutError(f"Tile {oldest['tile']} worker {oldest['worker']} exceeded "
                                 f"{request_timeout:g} s during {name}\n"
                                 f"Outstanding requests {json.dumps(outstanding)}")
        for key in finished:
            del deadlines[key]
        return finished, error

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
        watch(p)
        running[tile] += 1

    def fill(tile, k):
        for rank in range(k):
            if pipes[tile][rank] in requests:
                continue
            refill()
            if not levels.get(k):
                break
            send(tile, rank, k, levels[k].pop()[2])

    def advance(tile):
        refill()
        group = pipes[tile]
        # For an entire known shard, dispatch wider groups first. Once
        # such a queue is exhausted, no future request can reopen it.
        order = reversed(levels) if whole else iter(levels)
        for k in order:
            if levels[k] and k <= len(group):
                if whole and jobs is not None and len(group) > k:
                    # Before a heavier class starts, wait for the unused
                    # processes to relinquish their device contexts. Other
                    # tiles can keep working during teardown.
                    for rank, p in enumerate(group[k:], k):
                        p.send(None)
                        proc = jobs.pop(p)
                        retiring[proc.sentinel] = tile, rank, proc, p
                        watch(proc.sentinel)
                        running[tile] += 1
                    del group[k:]
                    return
                active[tile] = k
                fill(tile, k)
                return

    for tile, group in enumerate(pipes):
        if jobs is None:
            advance(tile)
        else:
            # A tile need not wait for workers on the other socket.
            running[tile] = len(group)
            for rank, p in enumerate(group):
                requests[p] = tile, rank, None, 'ready'
                watch(p)
    while requests or retiring:
        # Another tile can consume the end of a window. A previously
        # underfilled tile may now have work for its idle ranks. Keep
        # draining tiles out of this loop until all releases complete.
        while True:
            before = len(requests)
            for tile, k in active.items():
                if running[tile] < k:
                    fill(tile, k)
            if len(requests) == before:
                break
        finished, error = ready()
        if not finished and error is None:
            raise TimeoutError('No progress from the worker pool')
        # Preserve replies already waiting when a different worker timed
        # out. Never assign another record after detecting the timeout.
        for p in finished:
            if p in retiring:
                tile, _, proc, conn = retiring.pop(p)
                conn.close()
                proc.join(timeout=10)
                if proc.exitcode != 0:
                    raise RuntimeError(f'Worker exit status {proc.exitcode}')
                running[tile] -= 1
                if not running[tile] and error is None:
                    advance(tile)
                continue
            tile, rank, k, g = requests.pop(p)
            running[tile] -= 1
            try:
                item = p.recv()
            except (EOFError, ConnectionError) as exc:
                name = g if isinstance(g, str) else g['id']
                raise RuntimeError(f'Lost tile {tile} worker {rank} during {name}') from exc
            if isinstance(g, str):
                expected = 'released' if g == 'release' else 'ready'
                if item != expected:
                    raise ValueError(f'Expected {expected} acknowledgement')
                if not running[tile] and error is None:
                    advance(tile)
                continue
            if item['id'] != g['id'] or item['method'] != method(False, grid_response):
                raise ValueError('Unexpected result')
            values(g, item)  # Check exact geometry identity and finite values.
            item.update(tile=tile, worker=rank, limit=k)
            yield item
            if error is not None:
                continue
            refill()
            if levels.get(k):
                send(tile, rank, k, levels[k].pop()[2])
            elif not running[tile]:
                del active[tile]
                for other in range(k):
                    send(tile, other, k, 'release')
        if error is not None:
            raise error


def run(args, worker=perform):
    start = time.perf_counter()
    request_timeout = getattr(args, 'request_timeout', None)
    _check_request_timeout(request_timeout)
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
    initial = plan(islice(rows, args.window), args.workers, grid_response)
    peek = next(rows, None)
    whole = peek is None
    if not whole:
        rows = chain([peek], rows)
    batches = windows(initial)
    # Do not constrain a stream from the distribution in just its first
    # window. Later inputs can require a completely different worker mix.
    caps = tile_limits(initial, args.tiles) if whole else [args.workers] * args.tiles
    args.output.mkdir()
    prefix = None
    if getattr(args, 'checkpoint', False):
        from recovery import checkpoint, seal
        prefix = checkpoint(args)
    ctx = mp.get_context('spawn')
    limits = Counter()
    first = float('inf')
    last = -float('inf')
    passed = 0
    jobs = {}
    processes = []
    pipes = [[] for _ in range(args.tiles)]
    try:
        for rank in range(max(caps)):
            for tile, group in enumerate(pipes):
                if rank >= caps[tile]:
                    continue
                master, child = ctx.Pipe()
                proc = ctx.Process(target=worker, args=(child, tile, caps[tile]))
                proc.start()
                child.close()
                jobs[master] = proc
                processes.append(proc)
                group.append(master)
                time.sleep(.02)
        with (args.output / 'predictions.jsonl').open('x') as fp:
            for item in dispatch(batches, pipes, 3600, grid_response=grid_response,
                                 jobs=jobs, whole=whole, request_timeout=request_timeout):
                begin, end = item['start'], item['end']
                if not (start <= begin < end <= time.perf_counter()):
                    raise ValueError('Invalid worker timing interval')
                passed += int(item['converged'])
                limits[item['limit']] += 1
                first = min(first, item['start'])
                last = max(last, item['end'])
                if prefix is not None:
                    item['sha256'] = seal(prefix, item)
                emit(fp, item)
            if expected != sum(limits.values()):
                raise ValueError('Incomplete input')
        for group in pipes:
            for p in group:
                p.send(None)
        for proc in jobs.values():
            proc.join(timeout=120)
            if proc.exitcode != 0:
                raise RuntimeError(f'Worker exit status {proc.exitcode}')
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
        for p in processes:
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
                 tiles=args.tiles, launched_workers=caps, setup_s=first-start,
                 teardown_s=start+elapsed-last, end_to_end_s=elapsed, evaluation_wall_s=wall,
                 end_to_end_converged_per_hour=3600*passed/elapsed,
                 evaluation_converged_per_hour=3600*passed/wall)
    summary = args.output / 'summary.json'
    tmp = summary.with_suffix('.tmp')
    with tmp.open('x') as fp:
        emit(fp, stats)
    tmp.replace(summary)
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
    p.add_argument('--request-timeout', type=float, metavar='SECONDS',
                   help='Stop if any worker fails to reply within this interval, '
                   'even while others are making progress')
    p.add_argument('--checkpoint', action='store_true',
                   help='Record implementation and per-result checksums for recovery.py')
    p.add_argument('--window', type=int, default=4096,
                   help='Number of successive inputs to schedule together')
    args = p.parse_args()
    if args.window < 1:
        p.error('Expected a positive input window')
    raise SystemExit(run(args))
