# Copyright 2021-2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Measure packed OMol25 frames on one Aurora node, including slow workers.

Start once per node. The parent does not import a GPU runtime. Each worker
owns a single tile context, builds every molecule afresh, and, after warmup,
starts at a common barrier. No worker reuses an SCF result.
"""

import argparse
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import statistics
import tempfile
import time

# Tile groups in Aurora's flat Level Zero hierarchy. Leave spare CPU cores
# for the OS and runtime. Reuse the same affinity for workers sharing a tile.
FIRST_CORE = (1, 9, 17, 25, 33, 41, 53, 61, 69, 77, 85, 93)
MAX_WORKERS = {21: 6, 42: 4, 63: 2, 136: 1}
HARTREE_MEV = 27211.386245988
BOHR_ANGSTROM = 0.529177210903


def molecule(size):
    from pyscf import gto

    atoms = []
    # One to three (acetate- + NH4+ + 3 H2O) bio-organic ion-pair clusters = 63 atoms, charge=0, spin=0
    offsets = [(0.0, 0.0, 0.0), (6.5, 0.5, 0.2), (3.2, 6.0, 1.0)]
    base = [
        # Acetate
        ('C', (0.00, 0.00, 0.00)), ('C', (1.52, 0.00, 0.00)),
        ('O', (2.12, 1.09, 0.00)), ('O', (2.12, -1.09, 0.00)),
        ('H', (-0.39, 0.51, 0.89)), ('H', (-0.39, 0.51, -0.89)), ('H', (-0.39, -1.02, 0.00)),
        # Ammonium H-bonded to O
        ('N', (4.50, 1.20, 0.10)),
        ('H', (3.55, 1.15, 0.05)), ('H', (4.85, 2.15, 0.10)),
        ('H', (4.85, 0.72, 0.92)), ('H', (4.85, 0.72, -0.72)),
        # 3 waters
        ('O', (3.60, -2.80, 0.20)), ('H', (3.00, -2.05, 0.10)), ('H', (4.45, -2.40, 0.40)),
        ('O', (0.80, 3.10, 0.50)), ('H', (1.35, 2.30, 0.30)), ('H', (0.10, 2.75, 1.05)),
        ('O', (-1.80, -1.90, 1.20)), ('H', (-1.20, -2.55, 0.80)), ('H', (-2.60, -2.35, 1.40)),
    ]
    for ox, oy, oz in offsets[:size // 21]:
        for el, (x, y, z) in base:
            atoms.append((el, (x+ox, y+oy, z+oz)))
    return gto.M(atom=atoms, basis='def2-tzvpd', ecp='def2-tzvpd', charge=0, spin=0, verbose=0)


def enzyme(bundle):
    """Read a single QM/MM geometry. All input distances in the NPZ are nm."""
    import numpy as np
    from pyscf import gto

    with np.load(bundle, allow_pickle=False) as data:
        elements = data['qm_elements'].astype(str).reshape(-1)
        qm = 10. * np.asarray(data['qm_positions_nm'], dtype=np.float64)
        mm = 10. * np.asarray(data['mm_positions_nm'], dtype=np.float64).reshape(-1, 3)
        charges = np.asarray(data['mm_charges_e'], dtype=np.float64).reshape(-1)
        charge = int(data['charge'])
    if len(elements) != 136 or qm.shape != (136, 3) or len(charges) != len(mm):
        raise ValueError('Expected one 136-atom geometry with aligned MM arrays')
    mol = gto.M(atom=list(zip(elements.tolist(), qm.tolist())), charge=charge, spin=0,
                basis='def2-tzvpd', ecp='def2-tzvpd', verbose=0)
    return mol, mm, charges


def make_reference(size, path):
    """Compute a tight, live-VV10 double precision reference on one tile."""
    import numpy as np
    from gpu4pyscf.dft import rks

    mf = rks.RKS(molecule(size), xc='wb97m-v').density_fit(
        auxbasis='def2-universal-jkfit', only_dfj=False)
    mf.with_df.cderi_dtype = mf.with_df.cderi_compute_dtype = np.float64
    mf.small_rho_cutoff = 0
    mf.grids.level = 3
    mf.nlcgrids.level = 1
    mf.conv_tol = 1e-10
    mf.conv_tol_grad = 1e-6
    mf.max_cycle = 80
    energy = float(mf.kernel())
    if not mf.converged or not np.isfinite(energy):
        raise RuntimeError('Reference SCF failed')
    grad = mf.nuc_grad_method()
    grad.auxbasis_response = True
    grad.grid_response = False
    qm = np.asarray(grad.kernel())
    if qm.shape != (size, 3) or not np.isfinite(qm).all():
        raise RuntimeError('Invalid reference gradient')
    with path.open('xb') as f:
        np.savez(f, e_tot=energy, g_qm=qm)


def measure(args, tile, worker, barrier, output):
    """Prepare affinity before importing numpy, PySCF or the device runtime."""
    first = FIRST_CORE[tile]
    cores = list(range(first, first + 8))
    if args.pin_workers:
        cores = cores[worker::args.workers]
    os.sched_setaffinity(0, cores)
    threads = str(8 // args.workers)
    os.environ.update(ZE_AFFINITY_MASK=str(tile), ONEAPI_DEVICE_SELECTOR='level_zero:0',
                      OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads,
                      TBB_NUM_THREADS=threads, OPENBLAS_NUM_THREADS='1')

    import numpy as np
    from gpu4pyscf.dft.omol25 import evaluate_omol25
    from gpu4pyscf.lib import multi_gpu

    if multi_gpu.num_devices != 1:
        raise RuntimeError(f'Expected one visible device per worker on tile {tile}')

    if args.make_reference:
        make_reference(args.size, args.reference)
        return
    with np.load(args.reference, allow_pickle=False) as ref:
        energy, grad = float(ref['e_tot']), ref['g_qm']
        mm_grad = ref['g_mm'] if args.bundle else None
    if grad.shape != (args.size, 3):
        raise ValueError('Reference gradient shape does not match the molecule')
    with (output / f'{tile}-{worker}.jsonl').open('w') as fp:
        for frame in range(-args.warmup, args.frames):
            if frame == 0:
                barrier.wait(timeout=600)
            start = time.perf_counter()
            inputs = enzyme(args.bundle) if args.bundle else (molecule(args.size),)
            ready = time.perf_counter()
            result = evaluate_omol25(*inputs)
            end = time.perf_counter()
            qm = result['grad_qm']
            if qm.shape != grad.shape:
                raise RuntimeError('Unexpected QM gradient shape')
            de = float(abs(energy - result['energy']) * HARTREE_MEV / args.size)
            df = float(np.max(np.abs(grad - qm)) * HARTREE_MEV / BOHR_ANGSTROM)
            dmm = 0.
            if mm_grad is not None:
                mm = result['grad_mm']
                if mm.shape != mm_grad.shape or mm.shape != inputs[1].shape:
                    raise RuntimeError('Unexpected MM gradient shape')
                dmm = float(np.max(np.abs(mm_grad - mm)) * HARTREE_MEV / BOHR_ANGSTROM)
            if not (result['converged'] and de < 0.15 and df < 5.0 and dmm < 5.0):
                raise RuntimeError(f'Tile {tile}, worker {worker}, frame {frame} '
                                   f'failed parity (dE={de}, dF={df}, dF_MM={dmm})')
            row = dict(tile=tile, worker=worker, frame=frame, start=start, end=end,
                       evaluator_s=end-ready, build_s=ready-start, cycles=int(result['cycles']),
                       energy_error_meV_atom=de, force_error_meV_A=df, mm_error_meV_A=dmm)
            print(json.dumps(row, allow_nan=False), file=fp, flush=True)


def worker_main(args, tile, worker, barrier, output):
    try:
        measure(args, tile, worker, barrier, output)
    except BaseException:
        barrier.abort()
        raise


def summarize(rows, tiles, workers, frames):
    timed = [r for r in rows if r['frame'] >= 0]
    if len(timed) != tiles * workers * frames:
        raise RuntimeError('Incomplete worker output')
    wall = max(r['end'] for r in timed) - min(r['start'] for r in timed)
    mean = statistics.mean(r['evaluator_s'] for r in timed)
    return dict(tiles=tiles, workers_per_tile=workers, frames=len(timed),
                wall_s=wall, mean_evaluator_s=mean,
                mean_rate_per_tile=3600 * workers / mean,
                wall_rate_per_tile=3600 * len(timed) / (tiles * wall),
                wall_rate_all_tiles=3600 * len(timed) / wall,
                cycle_range=[min(r['cycles'] for r in timed), max(r['cycles'] for r in timed)],
                max_energy_error_meV_atom=max(r['energy_error_meV_atom'] for r in rows),
                max_mm_error_meV_A=max(r['mm_error_meV_A'] for r in rows),
                max_force_error_meV_A=max(r['force_error_meV_A'] for r in rows))


def run(args):
    context = mp.get_context('spawn')
    barrier = context.Barrier(args.tiles * args.workers)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        jobs = []
        try:
            for tile in range(args.tiles):
                for worker in range(args.workers):
                    proc = context.Process(target=worker_main,
                                           args=(args, tile, worker, barrier, folder))
                    proc.start()
                    jobs.append(proc)
                    time.sleep(0.1)
            # A native failure can bypass worker_main's exception handler.
            # Notice it even if earlier workers are still at the barrier.
            pending = {proc.sentinel: proc for proc in jobs}
            while pending:
                for fd in wait(pending):
                    proc = pending.pop(fd)
                    proc.join()
                    if proc.exitcode:
                        raise RuntimeError(f'Worker {proc.pid} exited with code {proc.exitcode}')
        finally:
            for proc in jobs:
                if proc.is_alive():
                    proc.terminate()
                    proc.join()
        if not args.make_reference:
            rows = [json.loads(line) for f in sorted(folder.glob('*.jsonl'))
                    for line in f.read_text().splitlines()]
            print(json.dumps(summarize(rows, args.tiles, args.workers, args.frames), indent=2))
            if args.output:
                with args.output.open('x') as fp:
                    for row in rows:
                        print(json.dumps(row), file=fp)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('size', type=int, choices=MAX_WORKERS)
    parser.add_argument('reference', type=Path, help='NPZ with e_tot and g_qm in atomic units')
    parser.add_argument('--bundle', type=Path, help='136-atom QM/MM NPZ, requires g_mm in reference')
    parser.add_argument('--make-reference', action='store_true')
    parser.add_argument('--tiles', type=int, default=1, choices=range(1, 13))
    parser.add_argument('--workers', type=int, default=1, help='processes per tile')
    parser.add_argument('--pin-workers', action='store_true', help='split CPU cores by worker')
    parser.add_argument('--frames', type=int, default=3, help='timed frames per worker')
    parser.add_argument('--warmup', type=int, default=1, help='untimed frames per worker')
    parser.add_argument('--output', type=Path, help='optional per-frame JSONL output')
    opts = parser.parse_args()
    if (opts.size == 136) != bool(opts.bundle):
        parser.error('Supply --bundle for the 136-atom benchmark only')
    if opts.bundle and opts.make_reference:
        parser.error('The 136-atom FP64 reference requires multiple tiles')
    if opts.make_reference and (opts.tiles != 1 or opts.workers != 1):
        parser.error('Use one worker on one tile to create a reference')
    if not 1 <= opts.workers <= MAX_WORKERS[opts.size] or opts.frames < 1 or opts.warmup < 0:
        parser.error('Invalid packing or frame count')
    run(opts)
