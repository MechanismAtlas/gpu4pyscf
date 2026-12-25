# Licensed under the Apache License, Version 2.0.
"""Profile one independent OMol25 calculation with synchronized phase timings.

Use a dedicated process with one visible tile. The extra synchronization
and subdivisions change the wall time. Use packing.py for throughput.
"""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
import inspect
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import gpu4pyscf
import cupy as cp
import numpy as np
from gpu4pyscf.df import df, df_jk, int3c2e_bdiv as bdiv, j_engine_3c2e as coulomb
from gpu4pyscf.df.grad import rhf as dfgrad
from gpu4pyscf.dft import gen_grid, numint, omol25, rks
from gpu4pyscf.grad import rhf as hfgrad, rks as dftgrad
from gpu4pyscf.gto.mole import SortedMole
from gpu4pyscf.lib import dpnp_helper as dp, multi_gpu
from gpu4pyscf.qmmm import itrf
from gpu4pyscf.scf import diis, hf

from counterfactuals import compare
from packing import BOHR_ANGSTROM, HARTREE_MEV, enzyme, molecule


def sync():
    cp.cuda.get_current_stream().synchronize()


class Profile(ExitStack):
    """Measure exclusive times by subtracting directly nested intervals."""

    def __init__(self):
        super().__init__()
        self.parents = []
        self.times = defaultdict(lambda: dict(exclusive_s=0., inclusive_s=0., calls=0))
        self.cycles = []

    def time_call(self, target, name, label):
        if not hasattr(target, name):  # Some sites exist only in newer builds.
            return
        run = getattr(target, name)

        @wraps(run)
        def measure(*args, **kw):
            key = label(*args, **kw) if callable(label) else label
            sync()
            self.parents.append(0.)
            start = perf_counter()
            try:
                return run(*args, **kw)
            finally:
                sync()
                total = perf_counter() - start
                children = self.parents.pop()
                if self.parents:
                    self.parents[-1] += total
                row = self.times[key]
                row['exclusive_s'] += total - children
                row['inclusive_s'] += total
                row['calls'] += 1

        if isinstance(inspect.getattr_static(target, name, None), staticmethod):
            measure = staticmethod(measure)
        self.enter_context(patch.object(target, name, measure))

    def trace_cycles(self):
        kernel = hf._kernel

        @wraps(kernel)
        def trace(mf, *args, **kw):
            callback = kw.get('callback')
            start = perf_counter()

            def observe(env):
                nonlocal start
                now = perf_counter()
                self.cycles.append(dict(
                    cycle=1 + int(env['cycle']), grid=int(mf.grids.level),
                    energy_eh=float(env['e_tot']), change_eh=float(env['e_tot'] - env['last_hf_e']),
                    orbital_gradient=float(env['norm_gorb']), delta_dm=float(env['norm_ddm']),
                    max_delta_dm=float(cp.max(cp.abs(env['dm'] - env['dm_last']))),
                    diis_size=0 if env['mf_diis'] is None else env['mf_diis'].get_num_vec(),
                    elapsed_s=now-start))
                start = perf_counter()
                if callback:
                    callback(env)

            return kernel(mf, *args, callback=observe, **{k: v for k, v in kw.items()
                                                        if k != 'callback'})

        self.enter_context(patch.object(hf, '_kernel', trace))

    def install(self, deep):
        self.trace_cycles()
        sites = (
            (omol25, 'evaluate_omol25', 'eval'),
            (hf, '_kernel', 'scf'),
            (gen_grid.Grids, 'build', 'grids'),
            (gen_grid.Grids, 'get_non0ao_idx', 'grids.index'),
            (itrf.QMMMSCF, 'get_hcore', 'hcore.mm'),
            (itrf.QMMMSCF, 'energy_nuc', 'enuc.mm'),
            (itrf.QMMMGrad, 'grad_nuc_mm', 'nuc.mm'),
            (itrf.QMMMGrad, 'grad_hcore_mm', 'grad.mm'),
            (diis.CDIIS, 'update', 'diis'),
            (diis.CDIIS, '_sdf_err_vec', 'diis.err'),
            (df_jk._DFHF, 'get_veff', 'veff'),
            (df_jk._DFHF, 'get_k', 'K'),
            (df_jk, 'get_j', 'J'),
            (df_jk, '_table_j', 'J.table'),
            (df_jk, '_coulomb_table', 'J.prepare'),
            (df_jk, 'solve_triangular', 'J.solve'),
            (df_jk, 'factorize_dm', 'K.factor'),
            (coulomb.Int3c2eOpt, 'build', 'J.build'),
            (coulomb.Int3c2eOpt, 'contract_dm', 'J.dm'),
            (coulomb.Int3c2eOpt, 'contract_auxvec', 'J.aux'),
            (coulomb.Int3c2eOpt, '_filter_active_pairs', 'J.filter'),
            (coulomb.Int3c2eOpt, 'ej_ip1', 'grad.J.ip'),
            (df.DF, 'build', lambda *a, **kw: 'cderi' if kw.get('build_cderi', True) else 'df.build'),
            (df, '_decompose_j2c', 'cderi.j2c'),
            (df, '_trgemm_p8', 'cderi.trgemm'),
            (df, '_whiten_in_place', 'cderi.trmm'),
            (df, '_apply_auxiliary_columns', 'aux.CTfast'),
            (bdiv, 'int2c2e', 'int2c2e'),
            (bdiv.Int3c2eOpt, 'build', 'intopt'),
            (bdiv.libvhf_rys, 'fill_int3c2e', 'cderi.fill'),
            (bdiv, '_recontract_cderi_gpu', 'cderi.recontract'),
            (dp, 'quantize_f64_to_i16_blk', 'cderi.pack16'),
            (dp, 'cast_transpose_f64_to_f32_into', 'cderi.pack32'),
            (SortedMole, 'apply_CT_dot', 'aux.CT'),
            (numint.NumInt, 'nr_rks', 'nr_rks'),
            (numint.NumInt, 'nr_nlc_vxc', 'nlc'),
            (numint, '_vv10_pairs', 'VV10.pairs'),
            (hfgrad.GradientsBase, 'kernel', 'grad'),
            (hfgrad.GradientsBase, '_hcore_energy', 'grad.h1e'),
            (dftgrad, 'get_exc', 'grad.vxc'),
            (dftgrad, '_get_denlc', 'grad.nlc'),
            (dfgrad, '_b_mo_from_cderi', 'grad.bmo'),
            (dfgrad, '_dm_oo_from_b_mo', 'grad.dmoo'),
            (dfgrad, '_j_energy_per_atom', 'grad.J'),
            (dfgrad, '_jk_energy_per_atom', 'grad.JK'),
            (dfgrad, 'int2c2e_ip1_per_atom', 'grad.j2c'),
            (dfgrad.libvhf_rys, 'sum_ejk_int3c2e_ip1', 'grad.rys.general'),
            (dfgrad.libvhf_rys, 'sum_ejk_int3c2e_ip1_with_tol', 'grad.rys.exchange'),
            (dfgrad.libvhf_rys, 'sum_ejk_int3c2e_ip1_striped', 'grad.rys.striped'),
            (dfgrad.libvhf_rys, 'sum_ejk_int3c2e_ip1_scheduled', 'grad.rys.scheduled'),
        )
        for target, name, label in sites:
            self.time_call(target, name, label)
        for name in ('get_init_guess', 'eig', 'check_linear_dependency', 'get_grad',
                     'get_fock', 'energy_tot', 'get_hcore', 'get_ovlp', 'get_occ', 'make_rdm1'):
            self.time_call(rks.RKS, name, name)

        try:
            from gpu4pyscf.dft import _omol25_scf as scf
        except ImportError:
            scf = None
        if scf is not None:
            self.time_call(scf.OccupiedSolver, '__call__', 'occupied')
            self.time_call(scf.CoarseExchange, '__call__', 'predictor')
            self.time_call(scf, '_checked_overlap', 'overlap')
            self.time_call(scf, '_checked_fock', 'full_fock')
            self.time_call(scf, '_occupied_eig', 'occupied.iteration')
        if deep:
            for name in ('eval_ao', '_eval_rho2', 'eval_rho', '_contract_rho_mgga',
                         '_scale_ao', '_tau_dot', 'add_sparse', '_vv10nlc', '_eval_wb97mv'):
                self.time_call(numint, name, name)
            for name in ('spk_arows', 'spk_decode_group', 'spk_decode_selected',
                         'spk_gemm', 'sycl_spgrad_transform',
                         'sycl_spgrad', 'mgga_bf16_pair', 'mgga_occupied_weights'):
                self.time_call(dp.libdpnp_helper, name, name)
            for name in ('onemkl_dgemm', 'onemkl_bfgemm_f32', 'onemkl_hgemm_f32'):
                self.time_call(cp.cuda.cublas._onemkl(), name, name)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('size', type=int, choices=(21, 42, 63, 136))
    parser.add_argument('reference', type=Path)
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--deep', action='store_true')
    args = parser.parse_args()
    if multi_gpu.num_devices != 1:
        parser.error('Expose one tile per process for a synchronous profile')
    if args.size == 136:
        if args.bundle is None:
            parser.error('--bundle is required for the enzyme')
        mol, *env = enzyme(args.bundle)
    else:
        mol, env = molecule(args.size), []
    with Profile() as profile:
        profile.install(args.deep)
        start = perf_counter()
        result = omol25.evaluate_omol25(mol, *env)
        wall = perf_counter() - start
    if env:
        errors = compare(mol, env, result, args.reference)
    else:
        with np.load(args.reference, allow_pickle=False) as ref:
            g = result['grad_qm']
            if g.shape != (mol.natm, 3) or g.shape != ref['g_qm'].shape:
                raise ValueError('Unexpected gradient shape')
            de = abs(float(ref['e_tot']) - result['energy']) * HARTREE_MEV / mol.natm
            df = float(np.max(np.abs(g - ref['g_qm']))) * HARTREE_MEV / BOHR_ANGSTROM
        errors = dict(ok=bool(result['converged'] and de < .15 and df < 5.),
                      energy_meV_atom=de, max_qm_meV_A=df)
    residual = wall - sum(row['exclusive_s'] for row in profile.times.values())
    print(json.dumps(dict(package=gpu4pyscf.__file__, natm=mol.natm, deep=args.deep,
                          wall_s=wall, residual_s=residual, timings=result['timings'],
                          cycles=profile.cycles, phases=profile.times, **errors), allow_nan=False))
    if not errors['ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
