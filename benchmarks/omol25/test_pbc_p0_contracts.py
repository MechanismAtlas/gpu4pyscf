"""CPU regression tests for P0 PBC QM/MM Ewald, Gaussian r->0 limits, and frozen-work algebra.

These tests run cleanly on CPU without CuPy/SYCL by loading the pure-NumPy/CuPy
functions directly from `gpu4pyscf.qmmm.pbc`, `itrf`, and `omol25` with NumPy
standing in for CuPy.
"""

from __future__ import annotations

import ast
import importlib.util
import itertools
import math
import pathlib
import sys
import types
import unittest

import numpy as np

try:
    from scipy.special import erf, erfc
except ImportError:  # pragma: no cover
    erf = np.vectorize(math.erf, otypes=[np.float64])
    erfc = np.vectorize(math.erfc, otypes=[np.float64])

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
G_DIR = REPO_ROOT / "gpu4pyscf"
ITRF_PY = G_DIR / "qmmm" / "pbc" / "itrf.py"
OMOL25_PY = G_DIR / "dft" / "omol25.py"

KE = 332.06371  # kcal mol^-1 Angstrom e^-2


def _load_ast_funcs(rel_path: str, names: list[str], ns: dict) -> None:
    src_path = G_DIR / rel_path
    root = ast.parse(src_path.read_text())
    selected = [
        f for f in ast.walk(root) if isinstance(f, ast.FunctionDef) and f.name in names
    ]
    found = {f.name for f in selected}
    missing = set(names) - found
    if missing:
        raise KeyError(f"Missing {missing} in {src_path}")
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(src_path), "exec"), ns)


class TestPbcP0Contracts(unittest.TestCase):
    def test_zero_mean_ewald_eta_and_shift_invariance_cube_and_rd(self):
        ns = {
            "np": np,
            "numpy": np,
            "cp": np,
            "contract": np.einsum,
            "erf": erf,
            "erfc": erfc,
            "logger": types.SimpleNamespace(debug=lambda *a, **k: None),
            "lib": types.SimpleNamespace(
                prange=lambda i, j, step: [(i, j)],
                cartesian_prod=lambda xs: np.asarray(list(itertools.product(*xs))),
            ),
            "cupy_helper": types.SimpleNamespace(get_avail_mem=lambda: 2**30),
            "pbc": types.SimpleNamespace(
                gto=types.SimpleNamespace(
                    cell=types.SimpleNamespace(
                        _estimate_rcut=lambda alpha, l, c, prec: math.sqrt(
                            max(-math.log(max(prec, 1e-16)), 1.0) / max(float(alpha), 1e-12)
                        )
                    )
                )
            ),
        }
        _load_ast_funcs(
            "qmmm/pbc/tools.py",
            ["get_multipole_tensors_pp", "get_multipole_tensors_pg"],
            ns,
        )
        _load_ast_funcs("qmmm/pbc/mm_mole.py", ["get_ewald_pot", "get_lattice_Ls"], ns)
        _load_ast_funcs("pbc/gto/cell.py", ["get_Gv_base", "get_Gv_weights"], ns)

        get_ewald_pot = ns["get_ewald_pot"]

        class _Cell:
            dimension = 3
            mesh = (67, 67, 67)
            rcut_hcore = 1.0
            precision = 1e-8
            get_lattice_Ls = ns["get_lattice_Ls"]
            get_Gv_weights = ns["get_Gv_weights"]

            def __init__(self, H, eta, charge_model="point"):
                self.H = np.asarray(H, dtype=np.float64)
                self.eta = float(eta)
                self.charge_model = charge_model

            def get_ewald_params(self):
                return self.eta, 36.0

            def lattice_vectors(self):
                return self.H

            def reciprocal_vectors(self):
                return 2.0 * np.pi * np.linalg.inv(self.H).T

        origin = np.zeros((1, 3))
        site = np.array([[9.0, 0.0, 0.0]])
        Q = -6.0
        M = -Q
        cells = [
            ("cube", 60.0 * np.eye(3)),
            (
                "RD",
                np.array(
                    [
                        [60.0, 0.0, 0.0],
                        [0.0, 60.0, 0.0],
                        [30.0, 30.0, 60.0 / math.sqrt(2.0)],
                    ]
                ),
            ),
        ]

        for model in ("point", "gaussian"):
            zetas = np.array([1.0 / (1.2**2)]) if model == "gaussian" else None
            for name, H in cells:
                vals = []
                for eta in (0.2, 0.3):
                    cell = _Cell(H, eta, charge_model=model)
                    vmm = get_ewald_pot(cell, origin, site, np.array([M]), zetas2=zetas)[0]
                    vqm = get_ewald_pot(cell, origin)[0][0, 0] * Q
                    cross = KE * Q * float(vmm[0])
                    image = KE * Q * float(vqm) / 2.0
                    vals.append(np.array([cross, image, cross + image]))

                    if eta == 0.2:
                        shifted = get_ewald_pot(
                            cell, origin, site + 2.0 * H[:1], np.array([M]), zetas2=zetas
                        )[0]
                        shift_err = abs(KE * Q * (float(shifted[0]) - float(vmm[0])))
                        self.assertLess(
                            shift_err,
                            1e-9,
                            f"{model}/{name} 2a1 shift error {shift_err:.3e} kcal/mol",
                        )

                eta_delta = np.max(np.abs(vals[1] - vals[0]))
                self.assertLess(
                    eta_delta,
                    1e-9,
                    f"{model}/{name} eta 0.2->0.3 drift {eta_delta:.3e} kcal/mol",
                )

    def test_gaussian_r_to_zero_taylor_continuity(self):
        added_shim = False
        if "scipy" not in sys.modules:
            try:
                import scipy.special  # noqa: F401
            except ImportError:
                sp = types.ModuleType("scipy")
                sps = types.ModuleType("scipy.special")
                sps.erf = erf
                sp.special = sps
                sys.modules["scipy"] = sp
                sys.modules["scipy.special"] = sps
                added_shim = True
        try:
            ns = {
                "np": np,
                "erf": erf,
                "_TWO_OVER_SQRT_PI": 2.0 / math.sqrt(math.pi),
                "_FOUR_OVER_3SQRT_PI": 4.0 / (3.0 * math.sqrt(math.pi)),
            }
            _load_ast_funcs(
                "qmmm/pbc/itrf.py",
                ["_gauss_erf_over_r", "_gauss_grad_factor"],
                ns,
            )
            erf_over_r = ns["_gauss_erf_over_r"]
            grad_factor = ns["_gauss_grad_factor"]

            expnts = np.array([1.5, 2.0, 0.8, 1.2])
            v0 = erf_over_r(np.zeros_like(expnts), expnts)
            g0 = grad_factor(np.zeros_like(expnts), expnts)
            np.testing.assert_allclose(v0, 2.0 * expnts / np.sqrt(np.pi), rtol=1e-14)
            np.testing.assert_allclose(
                g0, 4.0 * (expnts**3) / (3.0 * np.sqrt(np.pi)), rtol=1e-14
            )

            r_below = (1.0 - 1e-7) * 1e-3 / expnts
            r_above = (1.0 + 1e-7) * 1e-3 / expnts
            np.testing.assert_allclose(
                erf_over_r(r_below, expnts), erf_over_r(r_above, expnts), rtol=1e-12
            )
            np.testing.assert_allclose(
                grad_factor(r_below, expnts), grad_factor(r_above, expnts), rtol=1e-8
            )

            for r_val in (5e-4, 2e-3, 0.05, 0.25, 2.0):
                r = np.full_like(expnts, r_val)
                h = max(r_val * 1e-3, 1e-5)
                fd_df_dr = (erf_over_r(r + h, expnts) - erf_over_r(r - h, expnts)) / (2.0 * h)
                np.testing.assert_allclose(
                    grad_factor(r, expnts), -fd_df_dr / r, rtol=1e-6, atol=1e-12
                )
        finally:
            if added_shim:
                sys.modules.pop("scipy.special", None)
                sys.modules.pop("scipy", None)

    def test_frozen_work_between_with_and_without_pbc_ewald(self):
        ns = {"np": np}
        _load_ast_funcs("dft/omol25.py", ["_frozen_work_between"], ns)
        fw = ns["_frozen_work_between"]

        dm_tot = np.array([[1.2, 0.3], [0.3, 0.8]])
        h0 = np.array([[-0.5, 0.1], [0.1, -0.4]])
        h1 = np.array([[-0.7, 0.05], [0.05, -0.2]])
        mp = (
            np.array([0.2, -0.2]),
            np.array([[0.1, 0.0, -0.1], [0.0, 0.05, 0.0]]),
            np.zeros((2, 3, 3)),
        )
        ew0 = (np.array([0.1, 0.2]), np.zeros((2, 3)), np.zeros((2, 3, 3)))
        ew1 = (
            np.array([0.3, -0.1]),
            np.array([[0.05, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            np.zeros((2, 3, 3)),
        )

        op_d = {"dm_tot": dm_tot, "qm_multipoles": mp}
        op_0 = {"h1e": h0, "e_nuc": 0.25, "mm_ewald_pot": ew0}
        op_1 = {"h1e": h1, "e_nuc": 0.40, "mm_ewald_pot": ew1}
        expected = (
            float(np.einsum("ij,ji->", dm_tot, h1 - h0))
            + (0.40 - 0.25)
            + float(np.sum((ew1[0] - ew0[0]) * mp[0]))
            + float(np.sum((ew1[1] - ew0[1]) * mp[1]))
        )
        self.assertAlmostEqual(fw(op_d, op_1, op_0), expected, places=14)

    def test_ee_shards_keep_q_mm_in_fp64_on_roundtrip(self):
        spec = importlib.util.spec_from_file_location(
            "ee_shards_check", REPO_ROOT / "benchmarks" / "omol25" / "ee_shards.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        r1 = {
            "parent_snapshot_id": "p0",
            "probe_type": "native",
            "charge": 0,
            "multiplicity": 1,
            "is_pbc": True,
            "dft_settings_hash": "h0",
            "z_qm": np.array([8, 1, 1], dtype=np.int64),
            "r_qm_ang": np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]),
            "lattice_ang": np.eye(3) * 30.0,
            "r_mm_ang": np.array([[5.0, 0.0, 0.0], [5.96, 0.0, 0.0], [4.76, 0.93, 0.0]]),
            "q_mm": np.array([-0.834, 0.417, 0.417], dtype=np.float64),
            "a_mm_ang": np.array([0.60, 0.25, 0.25], dtype=np.float64),
        }
        r2 = dict(r1)
        r2["q_mm"] = r1["q_mm"] + np.array([1e-11, -5e-12, -5e-12], dtype=np.float64)
        self.assertNotEqual(
            mod.compute_ee_content_digest(r1), mod.compute_ee_content_digest(r2)
        )


if __name__ == "__main__":
    unittest.main()
