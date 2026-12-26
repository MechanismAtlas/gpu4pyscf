# Licensed under the Apache License, Version 2.0.
"""Direct two-center molecular auxiliary forces on Intel PVC."""
import ctypes
import numpy as np
import cupy as cp
from pyscf import gto


def _shell_data(aux, order):
    """Map each Cartesian shell to a first column and component stride."""
    n, nb = aux.nao, aux.nbas
    if (not aux.cart or not 0 < nb <= 4096 or not 0 < n <= 16384
            or not 0 < aux.natm <= 4096 or order.shape != (n,)
            or order.dtype not in (np.int32, np.int64)
            or not np.array_equal(np.sort(order), np.arange(n))):
        return None
    columns = (gto.ATOM_OF, gto.ANG_OF, gto.NCTR_OF, gto.NPRIM_OF,
               gto.PTR_EXP, gto.PTR_COEFF)
    atom, angular, nctr, nprim, exp_ptr, coef_ptr = aux._bas[:, columns].astype(np.int64).T
    if (not np.all(nctr == 1) or not np.all(angular[1:] >= angular[:-1])
            or angular[0] < 0 or angular[-1] > 4 or not np.all((nprim >= 1) & (nprim <= 16))
            or not np.all((atom >= 0) & (atom < aux.natm))
            or min(exp_ptr.min(), coef_ptr.min()) < 0
            or max((exp_ptr+nprim).max(), (coef_ptr+nprim).max()) > len(aux._env)):
        return None

    nf = (angular+1)*(angular+2)//2
    loc = np.r_[0, nf.cumsum()]
    if loc[-1] != n:
        return None
    start = order[loc[:-1]]
    step = np.where(nf == 1, 1, order[np.minimum(n-1, loc[:-1]+1)]-start)
    shell = np.repeat(np.arange(nb), nf)
    if (not np.all((step >= 1) & (step <= nb))
            or not np.array_equal(order, start[shell]+step[shell]*(np.arange(n)-loc[shell]))):
        return None
    meta = np.ascontiguousarray(np.column_stack((atom, nprim, start, step)), dtype=np.int32)
    ranges = np.r_[0, np.bincount(angular, minlength=5).cumsum()].astype(np.int32)

    # Match libcint's s and p coefficients. Higher Cartesian components
    # already have the required normalization in the sorted basis.
    env = np.zeros((nb, 35))
    env[:, :3] = aux.atom_coords()[atom]
    shell = np.repeat(np.arange(nb), nprim)
    slot = np.arange(len(shell))-np.repeat(nprim.cumsum()-nprim, nprim)
    exps = aux._env[exp_ptr[shell]+slot]
    coeff = aux._env[coef_ptr[shell]+slot]
    scale = np.where(angular < 2, np.sqrt((2*angular+1)/(4*np.pi)), 1.)
    env[shell, 3+slot] = exps
    env[shell, 19+slot] = coeff*scale[shell]
    if (not np.isfinite(env).all() or np.max(abs(env[:, :3])) >= 1.e4
            or not np.all((exps >= 1.e-8) & (exps <= 1.e9))
            or np.max(abs(coeff)) > 1.e20):
        return None
    return ranges, meta, env


def molecular_auxiliary(lib, aux, dm, order, omega, lr, sr):
    """Dispatch a pure Coulomb vector or symmetric exchange Gram matrix."""
    from gpu4pyscf.df._sparse_exchange import _supported
    from gpu4pyscf.gto.mole import SortedMole

    coulomb = order is None
    symbol = 'molecular_coulomb_gradient' if coulomb else 'molecular_auxiliary_gradient'
    kernel = getattr(lib, symbol, None)
    shape = (aux.nao,) if coulomb else (aux.nao, aux.nao)
    if (kernel is None or not isinstance(aux, SortedMole) or not _supported()
            or not isinstance(dm, cp.ndarray) or dm.dtype != np.float64
            or dm.shape != shape or not dm.flags.c_contiguous
            or (coulomb and (omega != 0. or lr != 1. or sr != 1.))
            or not (abs(omega) <= 1.e3 and abs(lr) <= 2. and abs(sr) <= 2.)):
        return None
    stripes = 128
    try:
        # The caller supplies a triangularly mirrored Gram on the large
        # path. On smaller matrices check the generic contraction directly.
        if not coulomb and aux.nao < 2048 and not bool(cp.all(dm == dm.T)):
            return None
        columns = np.arange(aux.nao, dtype=np.int32) if coulomb else cp.asnumpy(order)
        data = _shell_data(aux, columns)
        if data is None:
            return None
        ranges, meta, env = data
        # Reserve less memory than the n-by-n intermediate being replaced.
        if meta.nbytes+env.nbytes+8*(stripes+1)*aux.natm*3+4 > 8*int(aux.nao)**2:
            return None
        status = cp.zeros(1, dtype=np.int32)
        grad = cp.zeros((stripes, aux.natm, 3), dtype=np.float64)
        args = (cp.asarray(meta), cp.asarray(env), dm, grad, status)
    except cp.cuda.memory.OutOfMemoryError:
        return None

    ptr = ctypes.c_void_p
    rc = kernel(ptr(ranges.ctypes.data), *(ptr(x.data.ptr) for x in args),
                aux.nbas, aux.natm, aux.nao, stripes, ctypes.c_double(abs(omega)),
                ctypes.c_double(lr), ctypes.c_double(sr), ranges.size, *(x.size for x in args))
    if rc in (1, 2):
        return None
    if rc:
        raise RuntimeError(f'Molecular auxiliary gradient failed ({rc})')
    result = grad.sum(axis=0)
    if int(status.get()[0]):
        raise RuntimeError('Invalid molecular auxiliary gradient data')
    return result
