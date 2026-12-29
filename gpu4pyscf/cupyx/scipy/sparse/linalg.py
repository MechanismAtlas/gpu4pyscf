# gpu4pyscf/gpu4pyscf/cupyx/scipy/sparse/linalg.py
#
# Shim: re-export dpnp equivalents under the cupyx namespace, with a
# tol -> rtol translation for minres since cupyx uses `tol` but dpnp
# (matching modern scipy) uses `rtol`.

try:
    from dpnp.scipy.sparse.linalg import (
        LinearOperator,
        cg,
        gmres,
        minres as _dpnp_minres,
    )
    _USE_SCIPY = False
except ModuleNotFoundError:
    from scipy.sparse.linalg import (
        LinearOperator as _ScipyLinearOperator,
        cg,
        gmres,
        minres as _dpnp_minres,
    )
    from scipy.sparse.linalg._interface import _CustomLinearOperator
    _USE_SCIPY = True

    class LinearOperator(_CustomLinearOperator):
        """Device-aware LinearOperator shim when falling back to CPU scipy."""
        def __init__(self, shape, matvec, rmatvec=None, matmat=None, dtype=None,
                     rmatmat=None):
            super().__init__(shape, matvec, rmatvec=rmatvec, matmat=matmat,
                             dtype=dtype, rmatmat=rmatmat)

        def matvec(self, x):
            if hasattr(x, 'get') or hasattr(x, 'sycl_queue'):
                return self._matvec(x)
            return super().matvec(x)

        def rmatvec(self, x):
            if hasattr(x, 'get') or hasattr(x, 'sycl_queue'):
                return self._rmatvec(x)
            return super().rmatvec(x)


def _wrap_device_op(op, cp):
    if op is None or not isinstance(op, _ScipyLinearOperator):
        return op

    def _matvec(x):
        return cp.asnumpy(op._matvec(cp.asarray(x)))

    def _rmatvec(x):
        return cp.asnumpy(op._rmatvec(cp.asarray(x)))

    return _ScipyLinearOperator(op.shape, matvec=_matvec, rmatvec=_rmatvec, dtype=op.dtype)


def minres(A, b, x0=None, *, shift=0.0, tol=1e-5, maxiter=None,
           M=None, callback=None, check=False):
    """cupyx-style minres. Translates tol -> rtol and bridges device arrays on scipy fallback."""
    if _USE_SCIPY:
        import cupy as cp
        is_dev = hasattr(b, 'get') or hasattr(b, 'sycl_queue')
        b_in = cp.asnumpy(b) if is_dev else b
        x0_in = cp.asnumpy(x0) if (x0 is not None and (hasattr(x0, 'get') or hasattr(x0, 'sycl_queue'))) else x0
        A_in = _wrap_device_op(A, cp) if is_dev else A
        M_in = _wrap_device_op(M, cp) if is_dev else M
        dx, info = _dpnp_minres(
            A_in, b_in, x0_in,
            rtol=tol,
            shift=shift,
            maxiter=maxiter,
            M=M_in,
            callback=callback,
            check=check,
        )
        return (cp.asarray(dx) if is_dev else dx), info
    return _dpnp_minres(
        A, b, x0,
        rtol=tol,
        shift=shift,
        maxiter=maxiter,
        M=M,
        callback=callback,
        check=check,
    )


__all__ = ["LinearOperator", "minres", "cg", "gmres"]
