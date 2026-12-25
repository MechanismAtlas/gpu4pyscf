# Licensed under the Apache License, Version 2.0.
"""Bounded orbital minimization for small, stalled unrestricted calculations.

The density is a pair of occupied projectors. Only occupied to virtual
rotations change it. Carry the entire orthonormal frame so the coordinates
of transported tangent vectors, including the L-BFGS history, stay fixed.
Use the best density as an initial guess for an ordinary final SCF.
"""

from collections import deque

import numpy as np


def _blocks(flat, bases, nelec):
    offset = 0
    for c, n in zip(bases, nelec):
        size = (c.shape[1] - n) * n
        yield flat[offset:offset + size].reshape(c.shape[1] - n, n)
        offset += size


def _rotate(c, x, length):
    """Apply exp([[0, -X.T], [X, 0]]) to the right, with X = length * x."""
    if not x.size:
        return c.copy()
    u, angles, vt = np.linalg.svd(x, full_matrices=False)
    angles *= length
    sine = np.sin(angles)
    # Avoid subtracting nearly equal numbers in cos(theta) - 1.
    change = -2 * np.sin(.5 * angles)**2
    n = x.shape[1]
    occupied = c[:, :n] @ vt.T
    virtual = c[:, n:] @ u
    out = c.copy()
    out[:, :n] += (occupied * change + virtual * sine) @ vt
    out[:, n:] += (virtual * change - occupied * sine) @ u.T
    return out


def _gradient(bases, nelec, fock):
    return np.concatenate([
        (2 * (c[:, n:].T @ (f @ c[:, :n]))).ravel()
        for c, n, f in zip(bases, nelec, fock)
    ])


def _preconditioner(bases, nelec, fock, shift):
    """Inverse orbital energy differences in the current semicanonical basis."""
    frame = []
    for c, n, f in zip(bases, nelec, fock):
        occ, vir = c[:, :n], c[:, n:]
        eo, u = np.linalg.eigh(occ.T @ (f @ occ))
        ev, v = np.linalg.eigh(vir.T @ (f @ vir))
        gap = ev[:, None] - eo[None, :]
        # A spin crossing can give negative gaps. Keep the metric positive.
        frame.append((u, v, .5 / np.maximum(gap + shift, shift)))

    def apply(vector):
        result = []
        for x, (u, v, scale) in zip(_blocks(vector, bases, nelec), frame):
            result.append((v @ (scale * (v.T @ x @ u)) @ u.T).ravel())
        return np.concatenate(result)
    return apply


def _direction(gradient, history, apply):
    """Apply an L-BFGS inverse Hessian to the negative gradient."""
    q = gradient.copy()
    coeff = []
    for dx, dg, rho in reversed(history):
        alpha = rho * (q @ dx)
        coeff.append(alpha)
        q -= alpha * dg
    z = apply(q)
    if history:
        _, dg, rho = history[-1]
        # Limit rescaling when the last trial crossed a small gap.
        z *= np.clip(1 / (rho * (dg @ apply(dg))), .33, 2.)
    for (dx, dg, rho), alpha in zip(history, reversed(coeff)):
        z += dx * (alpha - rho * (dg @ z))
    return -z


def _minimize(bases, nelec, evaluate, limit, shift=.012, tol=4.e-6):
    """Count every fine-grid energy, including rejected line-search steps."""
    if limit < 1:
        raise ValueError('Orbital minimization requires a positive step budget')
    energy, fock, seed = evaluate(bases)
    if not np.isfinite(energy):
        raise RuntimeError('Nonfinite initial orbital energy')
    best = energy
    count = 1
    history = deque(maxlen=24)
    gradient = _gradient(bases, nelec, fock)
    iteration = 0
    while count < limit and np.linalg.norm(gradient) > tol:
        if iteration % 6 == 0:
            apply = _preconditioner(bases, nelec, fock, shift)
        step = _direction(gradient, history, apply)
        slope = gradient @ step
        if slope >= 0 or not np.isfinite(slope):
            break
        length = min(1., .9 / np.linalg.norm(step))
        for _ in range(min(6, limit - count)):
            trial = [_rotate(c, x, length)
                     for c, x in zip(bases, _blocks(step, bases, nelec))]
            value, new_fock, dm = evaluate(trial)
            count += 1
            finite = np.isfinite(value)
            if finite and value < best:
                best, seed = value, dm
            if finite and value < energy + 1.e-4 * length * slope:
                break
            # Safeguarded quadratic interpolation on this geodesic.
            factor = -.5 * length * slope / (value - energy - length * slope) if finite else .2
            length *= np.clip(factor, .08, .45)
        else:
            break
        new_gradient = _gradient(trial, nelec, new_fock)
        dx = length * step
        dg = new_gradient - gradient
        curvature = dx @ dg
        if curvature > 1.e-8 * np.linalg.norm(dx) * np.linalg.norm(dg):
            history.append((dx, dg, 1 / curvature))
        energy, bases, gradient, fock = value, trial, new_gradient, new_fock
        iteration += 1
    return seed, count


def spin_seed(mf, coeff, limit, *, tol=4.e-6):
    """Evaluate full-grid Fock matrices on the device, rotate small frames on the host."""
    import cupy as cp
    from gpu4pyscf.lib.cupy_helper import tag_array

    nelec = mf.mol.nelec
    h = mf.get_hcore()
    n = max(nelec)
    occupation = cp.asarray((np.arange(n)[None, :] < np.asarray(nelec)[:, None]).astype(float))

    def evaluate(bases):
        active = [c[:, :k] for c, k in zip(bases, nelec)]
        occupied = np.zeros((2, len(bases[0]), n))
        for i, block in enumerate(active):
            occupied[i, :, :block.shape[1]] = block
        dm = tag_array(cp.asarray(np.stack([c @ c.T for c in active])),
                       mo_coeff=cp.asarray(occupied), mo_occ=occupation)
        veff = mf.get_veff(mf.mol, dm)
        energy = float(mf.energy_tot(dm=dm, h1e=h, vhf=veff))
        return energy, cp.asnumpy(h + veff), dm

    return _minimize(list(cp.asnumpy(coeff)), nelec, evaluate, limit, tol=tol)
