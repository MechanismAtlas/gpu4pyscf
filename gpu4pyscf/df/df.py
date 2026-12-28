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


import ctypes
import contextlib
import cupy
from gpu4pyscf.lib.cusolver import eigh_std
import numpy as np
import cupy as cp
from cupyx.scipy.linalg import solve_triangular
from pyscf import lib
from pyscf.ao2mo.incore import iden_coeffs
from pyscf.df import addons, incore
from gpu4pyscf.lib.cupy_helper import (
    cholesky, contract, get_avail_mem, fill_symmetric, asarray, empty_mapped,
    ndarray)
from gpu4pyscf.lib import logger
from gpu4pyscf.lib import utils
from gpu4pyscf.lib import multi_gpu
from gpu4pyscf.df import int3c2e_bdiv
from gpu4pyscf.df import df_jk
from gpu4pyscf.gto.mole import SortedMole
from gpu4pyscf import __config__

libvhf_rys = int3c2e_bdiv.libvhf_rys
num_devices = multi_gpu.num_devices

MIN_BLK_SIZE = 256
ALIGNED = getattr(__config__, 'ao_aligned', 32)

LINEAR_DEP_THR = incore.LINEAR_DEP_THR

class DF(lib.StreamObject):

    # Automatically determine whether to use GPU memory to hold the cderi tensor.
    # When gpu memory is sufficient, cderi is cached in GPU memory. Otherwise,
    # transfer to the host memory
    use_gpu_memory = None
    int3c2e_cutoff = 1e-14
    cderi_dtype = np.float64
    cderi_compute_dtype = None
    occ_ri_k = False

    _keys = {'intopt', 'j_engine', 'nao', 'naux', 'cd_low', 'mol', 'auxmol',
             'use_gpu_memory', 'int3c2e_cutoff', 'cderi_dtype',
             'cderi_compute_dtype', 'j_auxbasis', 'occ_ri_k'}

    # These attributes are not available in PySCF. When accessing them from an
    # object created by to_gpu(), they may not be available.
    intopt = None
    j_engine = None
    nao = None
    naux = None

    def __init__(self, mol, auxbasis=None):
        self.mol = mol
        self.stdout = mol.stdout
        self.verbose = mol.verbose
        self.max_memory = mol.max_memory
        self._auxbasis = auxbasis
        self._j_auxbasis = None

        self.auxmol = None
        self._cderi = None
        self._cderi_idx = None
        self._cderi_scales = None
        self._rotated_metric = False
        self._clear_cderi_workspace()
        self._cd_j2c = None
        self._rsh_df = {}
        self._rsh_parameters = None

    __getstate__, __setstate__ = lib.generate_pickle_methods(
        excludes=('intopt', 'j_engine', '_cderi'))

    @property
    def auxbasis(self):
        return self._auxbasis
    @auxbasis.setter
    def auxbasis(self, x):
        if self._auxbasis != x:
            self.reset()
            self.auxmol = None
            self._auxbasis = x

    @property
    def j_auxbasis(self):
        return getattr(self, '_j_auxbasis', None)
    @j_auxbasis.setter
    def j_auxbasis(self, x):
        if getattr(self, '_j_auxbasis', None) != x:
            self._j_auxbasis = x
            self._j_auxmol = None
            self._j_engine_j = None
            self._cd_j2c_j = None
            self._inc_j_cache = None

    to_gpu = utils.to_gpu
    device = utils.device

    def to_cpu(self):
        from pyscf.df.df import DF
        return utils.to_cpu(self, out=DF(self.mol, auxbasis=self.auxbasis))

    def _fixed_geometry_intopt(self, mol, auxmol, cutoff):
        """Return a full-Coulomb pair list from this evaluation, if compatible."""
        if (getattr(self, '_fixed_geometry', False) and
                self.intopt is not None and
                getattr(self, '_pair_list_key', None) == (id(mol), id(auxmol), cutoff)):
            return self.intopt
        return None

    def build(self, *, direct_scf_tol=None,
              omega=None, lr_factor=None, sr_factor=None,
              build_cderi=True):
        mol = self.mol
        auxmol = self.auxmol
        log = logger.new_logger(mol, mol.verbose)
        t0 = log.init_timer()
        if auxmol is None:
            self.auxmol = auxmol = addons.make_auxmol(mol, self.auxbasis)
        self.nao = mol.nao
        self.naux = auxmol.nao

        # range_coulomb() makes a shallow DF copy. A full-Coulomb list
        # also bounds the mixed short/long range exchange integrals.
        intopt = None
        if not omega or (lr_factor is not None and lr_factor > 0):
            intopt = self._fixed_geometry_intopt(mol, auxmol, self.int3c2e_cutoff)
        if intopt is None:
            self.intopt = intopt = int3c2e_bdiv.Int3c2eOpt(mol, auxmol)
            intopt.mol = SortedMole.from_mol(mol, decontract=True)
            # Adjacent pairs share a quantization scale. A change in free
            # memory between frames can otherwise reorder nearly every
            # pair and change the SCF path. Still honor a tighter limit
            # when memory is scarce.
            quantized = (getattr(self, '_fixed_geometry', False)
                         and self.cderi_dtype == np.int16)
            intopt.build(cutoff=self.int3c2e_cutoff,
                         max_group_size=384 if quantized else None)
            if getattr(self, '_fixed_geometry', False):
                self._pair_list_key = ((id(mol), id(auxmol), self.int3c2e_cutoff)
                                       if not mol.omega and not auxmol.omega else None)
        if build_cderi:
            self._clear_cderi_workspace()
            log.debug(f"Building cderi for omega={omega}, lr_factor={lr_factor}, sr_factor={sr_factor}")
            self._rsh_parameters = (omega, lr_factor, sr_factor)
            local = None
            if omega and getattr(self, '_local_exchange_metric', False):
                from gpu4pyscf.df._exchange_metric import ExchangeMetric, ExchangeGradientMap
                local = ExchangeMetric()
                local.request_response = getattr(self, '_request_exchange_response', False)
            res = _cholesky_eri(
                intopt, omega=omega, lr_factor=lr_factor, sr_factor=sr_factor,
                use_gpu_memory=self.use_gpu_memory, cderi_dtype=self.cderi_dtype,
                sparse_aux=getattr(self, '_fixed_geometry', False),
                device_transform=getattr(self, '_keep_auxiliary_transform', False),
                return_aux_coef=True, local=local)
            self._rotated_metric = local is not None and local.active
            self._cderi, self._cderi_idx, coef, self._aux_sorting, self._cderi_scales = res
            if self._rotated_metric and local.response is not None:
                try:
                    if local.response.bind(self._cderi_idx[0], mol.nao):
                        self._exchange_response = local.response
                except cp.cuda.memory.OutOfMemoryError:
                    # The exchange fit is complete. Only skip the preconditioner.
                    self._exchange_response = None
            if (isinstance(coef, cp.ndarray)
                    or (self._rotated_metric and isinstance(coef, ExchangeGradientMap))):
                self._aux_coef_device, self._aux_coef_host = coef, None
            else:
                self._aux_coef_device, self._aux_coef_host = None, coef
            log.timer_debug1('cholesky_eri', *t0)
        return self

    def get_jk(self, dm, hermi=1, with_j=True, with_k=True, direct_scf_tol=None,
               omega=None, lr_factor=None, sr_factor=None):
        r'''Compute Coulomb (J) and exchange (K) matrices.

        Parameters
        ----------
        mol : pyscf.gto.Mole
            Mole object that defines the basis set and molecular geometry.
        dm : ndarray or sequence of ndarray
            Density matrix or a sequence of density matrices. If multiple density
            matrices are provided, the corresponding J and K matrices are computed
            for each input density matrix.
        hermi : int, optional
            Symmetry of the density matrix:
            - ``0``: no symmetry
            - ``1``: Hermitian
            - ``2``: anti-Hermitian
        with_j : bool, optional
            Whether to compute the Coulomb (J) matrix. If ``False``, the returned
            J matrix is ``None``.
        with_k : bool, optional
            Whether to compute the exchange (K) matrix. If ``False``, the returned
            K matrix is ``None``.
        omega : float, optional
            Range-separation parameter. Together with ``lr_factor`` and
            ``sr_factor``, defines the range-separated Coulomb operator used in
            exchange (K) matrix evaluation:
                lr_factor * erf(omega * r) / r + sr_factor * erfc(omega * r) / r.
        lr_factor : float, optional
            Scaling factor for the long-range interaction,
        sr_factor : float, optional
            Scaling factor for the short-range interaction,
        direct_scf_tol : float, optional
            Deprecated. Retained for backward compatibility only.

        Notes
        -----
        When omega, lr_factor, and sr_factor parameters are specified, the K matrix
        is computed using the attenuated Coulomb operator. The J matrix is not
        available in this mode. Requesting both J and K will raise an error.

        Returns
        -------
        (vj, vk)
        vj : ndarray or sequence of ndarray or None
            Coulomb matrices. The returned object has the same shape as the input
            density matrices. Returns ``None`` if ``with_j`` is ``False``.
        vk : ndarray or sequence of ndarray or None
            Exchange matrices. The returned object has the same shape as the input
            density matrices. Returns ``None`` if ``with_k`` is ``False``.
        '''
        if self.j_auxbasis is not None and with_j:
            assert omega is None or omega == 0
            vj = df_jk.get_j(self, dm, hermi)
            if not with_k:
                return vj, None
            with self.range_coulomb(omega, lr_factor, sr_factor) as dfobj:
                _, vk = df_jk.get_jk(dfobj, dm, hermi, False, True,
                                     omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)
            return vj, vk

        if not with_k and self._cderi is None:
            assert omega is None or omega == 0
            return df_jk.get_j(self, dm, hermi), None

        with self.range_coulomb(omega, lr_factor, sr_factor) as dfobj:
            if getattr(dfobj, '_rsh_parameters', None):
                if omega is None or omega == 0:
                    assert dfobj._rsh_parameters == (None, lr_factor, sr_factor) or dfobj._rsh_parameters == (0, lr_factor, sr_factor)
                else:
                    assert dfobj._rsh_parameters == (omega, lr_factor, sr_factor)
            if with_j and (omega is not None and omega != 0):
                raise RuntimeError(
                    'Cannot compute J matrix with a range-separated Coulomb operator. '
                    'J is only supported with the standard Coulomb operator (omega=0).')
            return df_jk.get_jk(dfobj, dm, hermi, with_j, with_k,
                                omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)

    def get_blksize(self, extra=0, nao=None, mem_fraction=0.3):
        '''
        extra for pre-calculated space for other variables
        '''
        if nao is None: nao = self.nao
        device_id = cp.cuda.Device().id
        cderi_sparse = self._cderi[device_id]
        naux_slice = cderi_sparse.shape[0]
        if naux_slice == 0:
            # On multiple GPUs, cderi_sparse might be a zero-sized array.
            # return a non-zero blksize to avoid potential issues in workspace
            # size estimation and offsets computation.
            return 1

        on_gpu = isinstance(cderi_sparse, cp.ndarray)
        if not on_gpu:
            # When cderi is stored on host memory, additional memory is required
            # to load data into GPU memory. The available memory for unpacked
            # 3-index cderi is smaller.
            mem_fraction *= .5

        mem_avail = get_avail_mem()
        word_avail = int(mem_avail * mem_fraction / 8)

        blksize = word_avail // (nao*nao + extra)
        if blksize > ALIGNED:
            blksize = blksize // ALIGNED * ALIGNED
        # Cap blksize on large bases so cached unpack scratch stays moderate
        # (~5.8 GB at nao=3384, blksize=64) while still saturating GEMM/SYRK.
        max_blk = 64 if nao >= 2000 else MIN_BLK_SIZE
        blksize = min(blksize, max_blk, naux_slice)
        # If a loop work buffer is already cached for this device, reuse its
        # exact blksize so every block stays C-contiguous (no strided slicing).
        cache = getattr(self, '_loop_work_by_dev', None)
        if cache is not None and device_id in cache:
            cached_full = cache[device_id][0]
            if cached_full is not None and cached_full.shape[0] == nao and cached_full.shape[1] == nao:
                blksize = min(cached_full.shape[2], naux_slice)
        logger.debug1(self.mol, f"{mem_avail/1e9:.3f} GB memory available on"
                      f"Device {device_id}, block size = {blksize}")
        assert blksize > 0
        return blksize

    def loop(self, blksize=None, unpack=True, unpack_tf32_pair=False,
             unpack_fp16_pair=False, unpack_bf16_pair=False, fp16_scale=1.0):
        ''' loop over cderi for the current device
            and unpack the CDERI in (Lij) format
        '''
        if self._cderi is None:
            self.build()

        device_id = cp.cuda.Device().id
        cderi_sparse = self._cderi[device_id]
        nao = self.nao
        naux_slice = cderi_sparse.shape[0]
        if blksize is None:
            blksize = self.get_blksize()
        blksize = min(blksize, naux_slice)
        if blksize == 0:
            # On multiple GPUs, cderi_sparse might be a zero-sized array
            return

        on_gpu = isinstance(cderi_sparse, cp.ndarray)
        cderi_dt = cderi_sparse.dtype
        default_work_dt = np.float64 if cderi_dt == np.int16 else cderi_dt
        work_dt = np.dtype(getattr(self, 'cderi_compute_dtype', None) or default_work_dt)
        cderi_scales = getattr(self, '_cderi_scales', None)
        dev_scales = cderi_scales[device_id] if (cderi_scales is not None and device_id < len(cderi_scales)) else None
        _fused_bf16 = bool(
            unpack and unpack_bf16_pair and on_gpu and
            work_dt == np.float32 and cderi_dt in (np.float32, np.int16)
        )
        _fused_fp16 = bool(
            not _fused_bf16 and unpack and unpack_fp16_pair and on_gpu and
            work_dt == np.float32 and cderi_dt in (np.float32, np.int16)
        )
        _fused_tf32 = bool(
            not _fused_bf16 and not _fused_fp16 and unpack and unpack_tf32_pair and on_gpu and
            work_dt == np.float32 and cderi_dt in (np.float32, np.int16)
        )

        if unpack:
            # Cache zero-initialized C-contiguous unpack buffers per device:
            # one for full blksize blocks and one for the tail remainder block
            # (if naux_slice % blksize != 0). Every yielded tensor is therefore
            # strictly C-contiguous in (nao, nao, nL), preventing strided slices
            # from triggering the slow dpnp.einsum fallback in df_jk.get_jk.
            rem = naux_slice % blksize
            _full_shape = (nao, nao, blksize)
            _rem_shape = (nao, nao, rem)
            if _fused_bf16 or _fused_fp16:
                cache_h = getattr(self, '_loop_work_fp16_by_dev', None)
                if cache_h is None:
                    cache_h = self._loop_work_fp16_by_dev = {}
                entry_h = cache_h.get(device_id)
                if (entry_h is None or entry_h[0].shape != _full_shape or
                        (rem > 0 and (entry_h[1] is None or entry_h[1].shape != _rem_shape))):
                    hi_full = cp.zeros(_full_shape, dtype=np.uint16)
                    hi_rem = cp.zeros(_rem_shape, dtype=np.uint16) if rem > 0 else None
                    lo_full = cp.zeros(_full_shape, dtype=np.uint16)
                    lo_rem = cp.zeros(_rem_shape, dtype=np.uint16) if rem > 0 else None
                    entry_h = (hi_full, hi_rem, lo_full, lo_rem)
                    cache_h[device_id] = entry_h
                work_full, work_rem, lo_full, lo_rem = entry_h
            else:
                cache = getattr(self, '_loop_work_by_dev', None)
                if cache is None:
                    cache = self._loop_work_by_dev = {}
                entry = cache.get(device_id)
                if (entry is None or entry[0].dtype != work_dt or
                        entry[0].shape != _full_shape or
                        (rem > 0 and (entry[1] is None or entry[1].shape != _rem_shape))):
                    work_full = cp.zeros(_full_shape, dtype=work_dt)
                    work_rem = cp.zeros(_rem_shape, dtype=work_dt) if rem > 0 else None
                    entry = (work_full, work_rem)
                    cache[device_id] = entry
                work_full, work_rem = entry
                if _fused_tf32:
                    cache_lo = getattr(self, '_loop_work_lo_by_dev', None)
                    if cache_lo is None:
                        cache_lo = self._loop_work_lo_by_dev = {}
                    entry_lo = cache_lo.get(device_id)
                    if (entry_lo is None or entry_lo[0].shape != _full_shape or
                            (rem > 0 and (entry_lo[1] is None or entry_lo[1].shape != _rem_shape))):
                        lo_full = cp.zeros(_full_shape, dtype=np.float32)
                        lo_rem = cp.zeros(_rem_shape, dtype=np.float32) if rem > 0 else None
                        entry_lo = (lo_full, lo_rem)
                        cache_lo[device_id] = entry_lo
                    lo_full, lo_rem = entry_lo

        src_idx = self._cderi_idx[0]
        if device_id == 0:
            pair_idx = cp.asarray(src_idx, dtype=np.int32)
        else:
            src_id = id(src_idx)
            if getattr(self, '_pair_idx_src_id', None) != src_id:
                self._pair_idx_by_dev = {}
                self._pair_idx_src_id = src_id
                self._pair_idx_host = np.asarray(
                    src_idx.get() if hasattr(src_idx, 'get') else src_idx,
                    dtype=np.int32)
            pair_idx = self._pair_idx_by_dev.get(device_id)
            if pair_idx is None:
                pair_idx = cp.asarray(self._pair_idx_host, dtype=np.int32)
                self._pair_idx_by_dev[device_id] = pair_idx
        npairs = len(pair_idx)
        if (unpack and getattr(self, '_fixed_geometry', False)
                and multi_gpu.num_devices == 1 and cderi_dt in (np.int16, np.float32)):
            # A diagonal shell block can contain both (i,j) and (j,i).
            # Keep all packed integrals and give the symmetric unpack a
            # single writer even when the two values use different scales.
            cached = getattr(self, '_unpack_indices', None)
            if cached is None or cached[0] is not src_idx:
                from gpu4pyscf.df._sparse_exchange import _first_indices
                addr = _first_indices(cp.asnumpy(pair_idx).copy(), nao)
                cached = self._unpack_indices = (src_idx, cp.asarray(addr))
            pair_idx = cached[1]
        if on_gpu:
            if _fused_bf16:
                from gpu4pyscf.lib.dpnp_helper import fill_symmetric_bf16_pair
            elif _fused_fp16:
                from gpu4pyscf.lib.dpnp_helper import fill_symmetric_fp16_pair
            elif _fused_tf32:
                from gpu4pyscf.lib.dpnp_helper import fill_symmetric_tf32_pair
            for p0, p1 in lib.prange(0, naux_slice, blksize):
                cderi_blk = cderi_sparse[p0:p1]
                if not unpack:
                    yield None, cderi_blk
                elif _fused_bf16:
                    w_hi = work_full if (p1 - p0) == blksize else work_rem
                    w_lo = lo_full if (p1 - p0) == blksize else lo_rem
                    fill_symmetric_bf16_pair(cderi_sparse.T, pair_idx, nao, p0, p1,
                                             w_hi, w_lo, scales=dev_scales)
                    yield (w_hi, w_lo), cderi_blk
                elif _fused_fp16:
                    w_hi = work_full if (p1 - p0) == blksize else work_rem
                    w_lo = lo_full if (p1 - p0) == blksize else lo_rem
                    fill_symmetric_fp16_pair(cderi_sparse.T, pair_idx, nao, p0, p1,
                                             w_hi, w_lo, scales=dev_scales,
                                             pre_scale=fp16_scale)
                    yield (w_hi, w_lo), cderi_blk
                elif _fused_tf32:
                    w_hi = work_full if (p1 - p0) == blksize else work_rem
                    w_lo = lo_full if (p1 - p0) == blksize else lo_rem
                    fill_symmetric_tf32_pair(cderi_sparse.T, pair_idx, nao, p0, p1,
                                             w_hi, w_lo, scales=dev_scales)
                    yield (w_hi, w_lo), cderi_blk
                else:
                    w_out = work_full if (p1 - p0) == blksize else work_rem
                    if dev_scales is not None:
                        out = fill_symmetric(cderi_sparse.T, pair_idx, nao, p0, p1,
                                             out=w_out, scales=dev_scales)
                    else:
                        out = fill_symmetric(cderi_sparse.T, pair_idx, nao, p0, p1,
                                             out=w_out)
                    yield out.transpose(2,0,1), cderi_blk

        else:
            buf = cp.empty((blksize, npairs), dtype=cderi_dt)
            buf_prefetch = cp.empty_like(buf)

            comput_stream = cp.cuda.get_current_stream()
            compute_event = cp.cuda.Event()
            io_stream = cp.cuda.stream.Stream(non_blocking=True)
            io_event = cp.cuda.Event()

            # Issue #1031: buf_prefetch may reuse memory from CuPy's pool.
            # When buf_prefetch.set() is launched on the non-blocking io_stream,
            # this memory may still be in use by the main stream (comput_stream).
            # io_stream must not access buf_prefetch until the main stream
            # finishes accessing the reused memory pool.
            compute_event.record(comput_stream)
            io_stream.wait_event(compute_event)
            buf_prefetch.set(cderi_sparse[:blksize], stream=io_stream)
            io_event.record(io_stream)

            for p0, p1 in lib.prange(0, naux_slice, blksize):
                compute_event.record(comput_stream)
                buf, buf_prefetch = buf_prefetch, buf
                cderi_blk = buf[:p1-p0]
                comput_stream.wait_event(io_event)

                # prefetch the next block
                p2 = min(naux_slice, p1 + blksize)
                if p1 < p2:
                    io_stream.wait_event(compute_event)
                    buf_prefetch[:p2-p1].set(cderi_sparse[p1:p2], stream=io_stream)
                    io_event.record(io_stream)

                if not unpack:
                    yield None, cderi_blk
                else:
                    w_out = work_full if (p1 - p0) == blksize else work_rem
                    if dev_scales is None:
                        out = fill_symmetric(cderi_blk.T, pair_idx, nao, 0, p1-p0,
                                             out=w_out)
                    else:
                        scales = cp.asarray(dev_scales[p0:p1])
                        out = fill_symmetric(cderi_blk.T, pair_idx, nao, 0, p1-p0,
                                             out=w_out, scales=scales)
                    yield out.transpose(2,0,1), cderi_blk

    def ao2mo(self, mo_coeffs, compact=True):
        '''Transform density-fitting integrals to MO integrals on GPU.'''
        if isinstance(mo_coeffs, (np.ndarray, cupy.ndarray)):
            if mo_coeffs.ndim != 2:
                raise ValueError('mo_coeffs must be a 2D array or four 2D arrays')
            mo_coeffs = (mo_coeffs,) * 4
        elif len(mo_coeffs) != 4:
            raise ValueError('mo_coeffs must contain four coefficient matrices')
        else:
            mo_coeffs = tuple(mo_coeffs)

        if any(mo.ndim != 2 or mo.shape[0] != self.mol.nao
               for mo in mo_coeffs):
            raise ValueError('MO coefficients must have shape (mol.nao, nmo)')
        if any(cupy.iscomplexobj(mo) for mo in mo_coeffs):
            raise NotImplementedError('GPU DF AO2MO does not support complex orbitals')

        ij_compact = compact and iden_coeffs(mo_coeffs[0], mo_coeffs[1])
        kl_compact = compact and iden_coeffs(mo_coeffs[2], mo_coeffs[3])
        same_pairs = (iden_coeffs(mo_coeffs[0], mo_coeffs[2]) and
                      iden_coeffs(mo_coeffs[1], mo_coeffs[3]))

        if self._cderi is None:
            self.build()
        # CuPy cannot copy non-contiguous array between devices.
        mo_coeffs = [cupy.asarray(mo, dtype=cupy.float64, order='C')
                     for mo in mo_coeffs]
        ni, nj, nk, nl = [mo.shape[1] for mo in mo_coeffs]
        nij = ni * (ni + 1) // 2 if ij_compact else ni * nj
        nkl = nk * (nk + 1) // 2 if kl_compact else nk * nl

        def transform():
            coeffs = [asarray(mo) for mo in mo_coeffs]
            eri = cupy.zeros((nij, nkl))

            def transform_pair(cderi, left, right, compact):
                buf = contract('Luv,up->Lpv', cderi, left)
                out = contract('Lpv,vq->Lpq', buf, right)
                if compact:
                    idx = cp.tril_indices(left.shape[1])
                    return out[:, idx[0], idx[1]]
                return out.reshape(len(cderi), -1)

            for cderi, _ in self.loop(unpack=True):
                lij = transform_pair(
                    cderi, coeffs[0], coeffs[1], ij_compact)
                lkl = lij if same_pairs else transform_pair(
                    cderi, coeffs[2], coeffs[3], kl_compact)
                contract('Li,Lj->ij', lij, lkl, beta=1, out=eri)
            return eri

        eri = multi_gpu.run(transform, non_blocking=True)
        return multi_gpu.array_reduce(eri, inplace=True)

    get_mo_eri = ao2mo

    def _clear_cderi_workspace(self):
        # A rebuild can change both the surviving pairs and the rank of
        # the auxiliary metric. Unpack buffers are only zeroed at creation,
        # and their extent also determines the block size in DF.loop.
        self._loop_work_by_dev = None
        self._loop_work_lo_by_dev = None
        self._loop_work_fp16_by_dev = None
        self._pair_idx_by_dev = None
        self._pair_idx_host = None
        self._pair_idx_src_id = None
        self._jk_buf_by_dev = None
        self._stf32_lo_by_dev = None
        self._sfp16_rhok_by_dev = None
        self._occ_rik_buf_by_dev = None
        self._sparse_exchange = None
        self._unpack_indices = None
        self._cderi_fp16_scale_by_dev = None
        self._occupied_fit = None
        self._exchange_response = None
        self._aux_coef_device = None
        self._aux_coef_host = None
        self._centered_gram = None

    def reset(self, mol=None):
        '''Reset mol and clean up relevant attributes for scanner mode'''
        if mol is not None:
            self.mol = mol
            self.auxmol = None
            self.intopt = None
            self._pair_list_key = None
            self.j_engine = None
            self._j_engine_j = None
            self._j_auxmol = None
        self._cderi = None
        self._cderi_idx = None
        self._cderi_scales = None
        self._rotated_metric = False
        self._clear_cderi_workspace()
        self._cd_j2c = None
        self._cd_j2c_j = None
        self._inc_j_cache = None
        self._j_table = None
        self._j_trisolve = None
        self._rsh_df = {}
        self._rsh_parameters = None
        return self

    @contextlib.contextmanager
    def range_coulomb(self, omega, lr_factor, sr_factor):
        if omega is None:
            omega = 0

        if omega == 0:
            yield self
            return

        mixed = lr_factor is not None and lr_factor > 0 and sr_factor is not None
        lr_factor = "%.6f" % lr_factor if lr_factor is not None else "None"
        sr_factor = "%.6f" % sr_factor if sr_factor is not None else "None"
        key = 'omega_%.6f_lr_factor_%s_sr_factor_%s' %(omega, lr_factor, sr_factor)
        if key in self._rsh_df:
            rsh_df = self._rsh_df[key]
        else:
            rsh_df = self.copy().reset()
            cutoff = getattr(self, '_exchange_cutoff', None)
            if (mixed and cutoff is not None and self.cderi_dtype == np.int16
                    and getattr(self, '_fixed_geometry', False)):
                # Build the conservative full-Coulomb bounds before changing
                # omega. Share just this list with the K gradient, leaving
                # the independently screened FP64 Coulomb integrals untouched.
                if self.auxmol is None:
                    # Exchange can be requested before the first J build.
                    self.auxmol = rsh_df.auxmol = addons.make_auxmol(self.mol, self.auxbasis)
                rsh_df.int3c2e_cutoff = cutoff
                rsh_df.build(build_cderi=False)
            self._rsh_df[key] = rsh_df
            if hasattr(self, '_dataname'):
                rsh_df._dataname = f'{self._dataname}-lr/{key}'
            logger.info(self, 'Create RSH-DF object %s for omega=%s', rsh_df, omega)
        rsh_df._prefer_sbf16_k = getattr(self, '_prefer_sbf16_k', False)

        mol = self.mol
        auxmol = self.auxmol

        mol_omega = mol.omega
        mol.omega = omega
        auxmol_omega = None
        if auxmol is not None:
            auxmol_omega = auxmol.omega
            auxmol.omega = omega

        assert rsh_df.mol.omega == omega
        if rsh_df.auxmol is not None:
            assert rsh_df.auxmol.omega == omega

        try:
            yield rsh_df
        finally:
            mol.omega = mol_omega
            if auxmol_omega is not None:
                auxmol.omega = auxmol_omega

    get_ao_eri = get_eri = NotImplemented

def cholesky_eri_gpu(intopt, mol, auxmol, cd_low,
                     omega=None, sr_only=False, use_gpu_memory=True):
    '''
    Returns:
        2D array of (naux,nao*(nao+1)/2) in C-contiguous
    '''
    import warnings
    from concurrent.futures import ThreadPoolExecutor
    from gpu4pyscf.lib.cupy_helper import tag_array
    warnings.warn(
        'cholesky_eri_gpu is deprecated',
        DeprecationWarning, stacklevel=2)

    GB = 1024*1024*1024

    naux = cd_low.shape[1]
    npairs = len(intopt.cderi_row)
    log = logger.new_logger(mol, mol.verbose)

    # Available memory on Device 0.
    avail_mem = get_avail_mem()

    if use_gpu_memory:
        # CDERI will be equally distributed to the devices
        # Other devices usually have more memory available than Device 0
        # CDERI will use up to 40% of the available memory
        use_gpu_memory = naux * npairs * 8 < 0.4 * avail_mem * num_devices

    if use_gpu_memory:
        log.debug("Saving CDERI on GPU")
    else:
        log.debug("Saving CDERI on CPU")

    _cderi = {}
    aux_blksize = (naux + num_devices - 1) // num_devices
    aux_blksize = (aux_blksize + ALIGNED - 1) // ALIGNED * ALIGNED
    for device_id in range(num_devices):
        p0 = min(aux_blksize*device_id, naux)
        p1 = min(aux_blksize*(device_id+1), naux)
        #for device_id, (p0,p1) in enumerate(lib.prange(0, naux, aux_blksize)):
        if use_gpu_memory:
            with cupy.cuda.Device(device_id):
                _cderi[device_id] = cupy.empty([p1-p0, npairs])
            log.debug(f"CDERI size {_cderi[device_id].nbytes/GB:.3f} GB on Device {device_id}")
        else:
            _cderi[device_id] = empty_mapped((p1-p0, npairs), dtype=np.float64)

    npairs_per_ctr = [len(intopt.ao_pairs_row[cp_ij_id]) for cp_ij_id in range(len(intopt.log_qs))]

    npairs_per_ctr = np.array(npairs_per_ctr)
    total_task_list = np.argsort(npairs_per_ctr)
    task_list_per_device = []
    for device_id in range(num_devices):
        task_list_per_device.append(total_task_list[device_id::num_devices])

    cd_low_f = cupy.asarray(cd_low, order='F')
    cd_low_f = tag_array(cd_low_f, tag=cd_low.tag)

    cupy.cuda.get_current_stream().synchronize()
    futures = []
    with ThreadPoolExecutor(max_workers=num_devices) as executor:
        for device_id in range(num_devices):
            task_list = task_list_per_device[device_id]
            future = executor.submit(_cderi_task, intopt, cd_low_f, task_list, _cderi, aux_blksize,
                                     omega=omega, sr_only=sr_only, device_id=device_id)
            futures.append(future)

    for future in futures:
        future.result()

    if not use_gpu_memory:
        cupy.cuda.Device().synchronize()

    return _cderi

def _cderi_task(intopt, cd_low, task_list, _cderi, aux_blksize,
                omega=None, sr_only=False, device_id=0):
    ''' Execute CDERI tasks on one device
    '''
    from gpu4pyscf.lib.cupy_helper import cart2sph, copy_array
    from gpu4pyscf.df import int3c2e
    nq = len(intopt.log_qs)
    mol = intopt.mol
    naux = cd_low.shape[1]
    naoaux = cd_low.shape[0]
    npairs = [len(intopt.ao_pairs_row[cp_ij]) for cp_ij in range(len(intopt.log_qs))]
    pairs_loc = np.append(0, np.cumsum(npairs))
    with cupy.cuda.Device(device_id):
        stream = cupy.cuda.get_current_stream()
        assert isinstance(mol.verbose, int)
        log = logger.new_logger(mol, mol.verbose)
        t1 = log.init_timer()
        cd_low_tag = cd_low.tag
        cd_low = asarray(cd_low)

        cart_ao_loc = intopt.cart_ao_loc
        aux_ao_loc = intopt.aux_ao_loc
        ao_loc = intopt.ao_loc
        for cp_ij_id in task_list:
            cpi = intopt.cp_idx[cp_ij_id]
            cpj = intopt.cp_jdx[cp_ij_id]
            li = intopt.angular[cpi]
            lj = intopt.angular[cpj]
            i0, i1 = cart_ao_loc[cpi], cart_ao_loc[cpi+1]
            j0, j1 = cart_ao_loc[cpj], cart_ao_loc[cpj+1]
            ni = i1 - i0
            nj = j1 - j0
            if sr_only:
                # TODO: in-place implementation or short-range kernel
                ints_slices = cupy.zeros([naoaux, nj, ni], order='C')
                for cp_kl_id, _ in enumerate(intopt.aux_log_qs):
                    k0 = aux_ao_loc[cp_kl_id]
                    k1 = aux_ao_loc[cp_kl_id+1]
                    int3c2e.get_int3c2e_slice(intopt, cp_ij_id, cp_kl_id, out=ints_slices[k0:k1])
                if omega is not None:
                    ints_slices_lr = cupy.zeros([naoaux, nj, ni], order='C')
                    for cp_kl_id, _ in enumerate(intopt.aux_log_qs):
                        k0 = aux_ao_loc[cp_kl_id]
                        k1 = aux_ao_loc[cp_kl_id+1]
                        # Preserve the Coulomb block until the LR subtraction.
                        int3c2e.get_int3c2e_slice(intopt, cp_ij_id, cp_kl_id, out=ints_slices_lr[k0:k1], omega=omega)
                    ints_slices -= ints_slices_lr
            else:
                # Initialization is required due to cutensor operations later
                ints_slices = cupy.zeros([naoaux, nj, ni], order='C')
                for cp_kl_id, _ in enumerate(intopt.aux_log_qs):
                    k0 = aux_ao_loc[cp_kl_id]
                    k1 = aux_ao_loc[cp_kl_id+1]

                    int3c2e.get_int3c2e_slice(intopt, cp_ij_id, cp_kl_id, out=ints_slices[k0:k1], omega=omega)
            if lj>1 and not mol.cart: ints_slices = cart2sph(ints_slices, axis=1, ang=lj)
            if li>1 and not mol.cart: ints_slices = cart2sph(ints_slices, axis=2, ang=li)

            i0, i1 = ao_loc[cpi], ao_loc[cpi+1]
            j0, j1 = ao_loc[cpj], ao_loc[cpj+1]

            row = intopt.ao_pairs_row[cp_ij_id] - i0
            col = intopt.ao_pairs_col[cp_ij_id] - j0

            ints_slices_f= cupy.empty([naoaux,len(row)], order='F')
            ints_slices_f[:] = ints_slices[:,col,row]
            ints_slices = None
            if cd_low_tag == 'eig':
                cderi_block = cupy.dot(cd_low.T, ints_slices_f)
                ints_slices = None
            elif cd_low_tag == 'cd':
                cderi_block = solve_triangular(cd_low, ints_slices_f, lower=True, overwrite_b=True)
            else:
                raise RuntimeError('Tag is not found in lower triangular matrix.')
            t1 = log.timer_debug1(f'solve {cp_ij_id} / {nq} on Device {device_id}', *t1)

            # TODO:
            # 1) async data transfer
            # 2) auxiliary basis in the last dimension

            # if CDERI is saved on CPU
            ij0 = pairs_loc[cp_ij_id]
            ij1 = pairs_loc[cp_ij_id+1]
            if isinstance(_cderi[0], np.ndarray):
                for slice_id, (p0,p1) in enumerate(lib.prange(0, naux, aux_blksize)):
                    tmp = cupy.array(cderi_block[p0:p1], order='C', copy=True)
                    stream.synchronize()
                    copy_array(tmp, _cderi[slice_id][:p1-p0,ij0:ij1])
                    stream.synchronize()
            elif num_devices > 1:
                # Multi-GPU case, copy data to other Devices
                for dev_id, (p0,p1) in enumerate(lib.prange(0, naux, aux_blksize)):
                    # Making a copy for contiguous data transfer
                    tmp = cupy.array(cderi_block[p0:p1], order='C', copy=True)
                    with cupy.cuda.Device(dev_id):
                        tmp = copy_array(tmp)
                        _cderi[dev_id][:,ij0:ij1] = tmp
            else:
                _cderi[0][:,ij0:ij1] = cderi_block
            t1 = log.timer_debug1(f'transfer data for {cp_ij_id} / {nq} on Device {device_id}', *t1)
    return

def _store_quantized_blocks(out, scales, values, block, count, start):
    """Use the same block scales for device and host-backed CDERIs."""
    from gpu4pyscf.lib.dpnp_helper import quantize_f64_to_i16_blk
    naux, npairs = out.shape
    if isinstance(out, np.ndarray):
        # The full tensor does not fit on the device. Stage just this
        # panel, including any partially filled final block.
        groups = scales.shape[1] // ((npairs + 63) // 64)
        p = 64 * block
        width = min(count * 64, npairs - p)
        q = cp.empty((naux, width), dtype=np.int16)
        scale = cp.empty((naux, count * groups), dtype=np.float32)
        quantize_f64_to_i16_blk(q, scale, values, 0, naux, 0, count, start)
        out[:, p:p+width] = q.get()
        scales[:, block*groups:(block+count)*groups] = scale.get()
    else:
        quantize_f64_to_i16_blk(out, scales, values, 0, naux, block, count, start)


def _pack_auxiliary_block(out, scales, boundary, values, first):
    """Quantize a consecutive panel, completing a split block on the GPU.

    Panels are submitted in increasing pair order on one in-order queue.
    A block straddling a panel boundary cannot be scaled until the last
    pair arrives. Keep just this one block between panels, even when it
    spans several small panels.
    """
    npairs = out.shape[1]
    stop = first + len(values)
    block, offset = divmod(first, 64)
    start = 0
    if offset:
        start = min(len(values), 64 - offset)
        boundary[offset:offset+start] = values[:start]
        if offset + start == 64 or stop == npairs:
            _store_quantized_blocks(out, scales, boundary, block, 1, 0)
        if start == len(values):
            return
        block += 1
    # The kernel masks pairs past the end of the complete integral tensor.
    end = (stop + 63) // 64 if stop == npairs else stop // 64
    if end > block:
        _store_quantized_blocks(out, scales, values, block, end - block, start)
    if end * 64 < stop:
        boundary[:stop - end*64] = values[end*64 - first:]


def _cholesky_eri(intopt, *, omega=None, lr_factor=None, sr_factor=None,
                  use_gpu_memory=None, cderi_dtype=np.float64,
                  return_aux_coef=False, sparse_aux=False, device_transform=False,
                  local=None):
    assert isinstance(intopt, int3c2e_bdiv.Int3c2eOpt)
    if intopt._int3c2e_envs is None:
        intopt.build()
    cderi_dtype = np.dtype(cderi_dtype)
    is_i16 = (cderi_dtype == np.int16)
    cderi_scales = None
    sorted_mol = intopt.mol
    mol = sorted_mol.mol
    log = logger.new_logger(mol)
    auxmol = intopt.auxmol
    naux_sorted = auxmol.nao
    num_devices = multi_gpu.num_devices
    # Keep 64-pair transfers but limit quantization noise from nearby core
    # integrals. A scale per 16 pairs costs 0.25 extra bytes per integral.
    # Compact systems can afford a scale per four pairs in explicit int16.
    groups = 1
    if is_i16 and sparse_aux and num_devices == 1:
        from gpu4pyscf.lib.dpnp_helper import libdpnp_helper
        if not hasattr(libdpnp_helper, 'spk_decode_group'):
            raise RuntimeError('Rebuild the SYCL libraries for grouped int16 scales')
        groups = 16 if mol.nao < 1200 else 4

    # When the basis set does not contain general contractions, sorted_mol are
    # simply an reordering of the original mol bases.
    recontract_bas = cp.asnumpy(sorted_mol.recontract_bas)
    needs_recontraction = any(recontract_bas[:,int3c2e_bdiv.NCTR_OF] != 1)

    mem_avail = get_avail_mem(exclude_memory_pool=True)
    word_avail = mem_avail // 8
    batch_size = int(word_avail * .2) // naux_sorted
    if num_devices == 1 and (cderi_dtype == np.float32 or is_i16):
        # Keep scratch buffers compact (~2-4 GB) so large float32/int16 cderi
        # tensors stay 100% HBM-resident on a single GPU tile.
        batch_size = max(4096, min(batch_size, 32768))

    _is_sycl_build = bool(getattr(cp, '__gpu4pyscf_cupy_facade__', False))
    # For a compact single-tile fit that would use one FP64 batch,
    # the angular groups can share the original spherical workspace.
    # Require the *unsplit* square even before screening any AO pairs.
    join_fp64 = (
        _is_sycl_build and sparse_aux and num_devices == 1 and local is None
        and use_gpu_memory is not False and not needs_recontraction and not mol.cart
        and cderi_dtype == np.float64 and 256 <= mol.nao <= 640
        and naux_sorted <= 2048 and batch_size >= mol.nao**2
        and omega == -.3 and lr_factor == 1. and sr_factor is not None
        and abs(sr_factor-.15) <= 1.e-12)
    if join_fp64:
        batch_size = 32768
    current_device = cp.cuda.device.get_device_id()
    eval_j3c, aux_sorting, ao_pair_offsets, _, clone_context = intopt.int3c2e_evaluator(
        ao_pair_batch_size=batch_size, reorder_aux=not _is_sycl_build,
        return_clone_context=True,
        omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)
    cderi_batch_size = int(max(ao_pair_offsets[1:] - ao_pair_offsets[:-1]))
    batch_size = cderi_batch_size
    # * When the get_avail_mem() returns a small amount of memory, the actual
    #   size (cderi_batch_size) can be larger than the input batch_size.
    #   This cderi_batch_size should not be used to initialize eval_j3c for
    #   other devices. It may produce a different batches patterns.
    # * When multi-gpu is enabled, clone_context is used to clone eval_j3c on
    #   different GPUs, to ensure the same offsets, and same pair_addresses are
    #   created across devices.
    num_batches = len(ao_pair_offsets) - 1

    if needs_recontraction:
        recontract, ao_pair_counts, contracted_ao_pair_counts, pair_addresses = \
                int3c2e_bdiv._create_pair_recontractor(sorted_mol, clone_context)
        cderi_offsets = np.append(0, np.cumsum(contracted_ao_pair_counts))
        cderi_batch_size = int(max(contracted_ao_pair_counts))
        cderi_npairs = len(pair_addresses)
        pair_addresses = asarray(pair_addresses)
        rows, cols = divmod(pair_addresses, mol.nao)
        diag_addrs = cp.where(rows == cols)[0]
        cderi_idx = (pair_addresses, diag_addrs)
    else:
        cderi_offsets = ao_pair_offsets
        pair_addresses, diag_addrs = intopt.pair_and_diag_indices()
        cderi_npairs = len(pair_addresses)
        pair_addresses = cp.asarray(pair_addresses, dtype=np.int32)
        cderi_idx = (pair_addresses, diag_addrs)

    aux_coef = inv_lt = tag = None
    if (local is not None and _is_sycl_build and num_devices == 1
            and sparse_aux and is_i16 and isinstance(aux_sorting, slice)
            and not needs_recontraction and num_batches >= 4 and use_gpu_memory is not False):
        local.factor_gradient = device_transform and return_aux_coef
        aux_coef = local.prepare(auxmol, omega, lr_factor, sr_factor, mem_avail,
                                 cderi_npairs, batch_size, groups=16)
        if aux_coef is not None:
            # Rotating the fit can place large and diffuse components
            # together. Limit rounding noise to groups of four pairs.
            groups = 16
    if aux_coef is None:
        local = None
        aux_coef, tag, inv_lt = _decompose_j2c(
            auxmol, aux_sorting, omega, lr_factor, sr_factor,
            return_inv_lt=_is_sycl_build,
            verify_metric=_is_sycl_build and sparse_aux)
    if num_devices > 1:
        # cupy cannot copy non-contiguous array aux_coef[:,aux0:aux1] between
        # devices. This slicing is a contiguous array in the F-order storage.
        aux_coef = cp.asarray(aux_coef, order='F')

    naux = aux_coef.shape[1]
    naux_per_device = min(naux, (naux + num_devices - 1) // num_devices)

    cp.get_default_memory_pool().free_all_blocks()
    # Keep the original full raw allocation in admission decisions.
    word_avail -= (cderi_npairs if join_fp64 else batch_size) * naux_sorted
    if needs_recontraction:
        word_avail -= batch_size * naux_per_device
    if cderi_dtype == np.float32 or is_i16:
        word_avail -= batch_size * naux_per_device

    # Put cderi on GPU whenever possible
    cderi_bytes = cderi_npairs * cderi_dtype.itemsize * naux
    if is_i16:
        cderi_bytes += ((cderi_npairs + 63) // 64) * groups * 4 * naux
    on_gpu = True
    if use_gpu_memory is False:
        on_gpu = False
    elif cderi_bytes > word_avail * 8 * 0.95 * num_devices:
        if use_gpu_memory:
            cderi_size = cderi_bytes / num_devices * 1e-9
            raise MemoryError(f'Not enough GPU memory. cderi size = {cderi_size:.2f} GB')
        on_gpu = False
    log.debug1('mem_avail=%.3f MB on_gpu=%s, dtype=%s, nao_pairs=%d, naux_per_device=%d, batch_size=%d, num_batches=%d',
               mem_avail, on_gpu, cderi_dtype.name, cderi_npairs, naux_per_device, batch_size, num_batches)

    # The fixed-geometry RKS gradient uses the same transformation. Retain
    # its existing device allocation only when the packed fit fits easily.
    retain = (device_transform and return_aux_coef and _is_sycl_build and on_gpu
              and num_devices == 1 and is_i16 and isinstance(aux_sorting, slice)
              and cderi_bytes + 4 * aux_coef.nbytes + 2.e9 < word_avail * 8)
    if not retain and local is not None and local.factor_gradient:
        from gpu4pyscf.df._exchange_metric import ExchangeGradientMap
        if isinstance(aux_coef, ExchangeGradientMap):
            aux_coef = aux_coef.dense()
    aux_coef_host_ret = aux_coef.get() if return_aux_coef and not retain else None

    if not on_gpu:
        host_scales = None
        if is_i16 and _is_sycl_build:
            if num_devices == 1:
                host_scales = np.empty((naux, ((cderi_npairs + 63) // 64) * groups),
                                       dtype=np.float32)
                cderi_scales = [host_scales]
            else:
                # Distributed panels can arrive out of order and share a
                # scale block. Never cast unscaled integrals to integers.
                cderi_dtype = np.dtype(np.float32)
        mapped_cpu = True
        try:
            cderi_cpu = empty_mapped((naux, cderi_npairs), dtype=cderi_dtype)
        except Exception:
            # Large host-USM allocations can exceed driver single-buffer limits
            # (e.g. >64 GB on Intel PVC); fall back to pageable host NumPy.
            mapped_cpu = False
            cderi_cpu = np.empty((naux, cderi_npairs), dtype=cderi_dtype)

        _is_sycl = bool(getattr(cp, '__gpu4pyscf_cupy_facade__', False))
        aux_coef_host = aux_coef_host_ret if aux_coef_host_ret is not None else (
            aux_coef.get() if (_is_sycl and num_devices > 1) else None)

        def proc(batch_iter):
            device_id = cp.cuda.device.get_device_id()
            c = cp.asarray(aux_coef_host if aux_coef_host is not None else aux_coef)
            _eval_j3c = eval_j3c
            if device_id != current_device:
                _eval_j3c = intopt.int3c2e_evaluator(
                    reorder_aux=True, clone_context=clone_context,
                    omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)[0]

            work = cp.empty(naux_sorted * batch_size)
            work2 = cp.empty(naux * batch_size)
            if host_scales is not None:
                boundary = cp.empty((64, naux), dtype=np.float64)
            if needs_recontraction:
                work1 = cp.empty(naux * cderi_batch_size)

            my_batches = range(device_id, num_batches, num_devices) if _is_sycl else batch_iter
            for batch_id in my_batches:
                log.debug1('processing cderi batch %d', batch_id)
                j3c = _eval_j3c(shl_pair_batch_id=batch_id, out=work)
                cderi_gpu = ndarray((j3c.shape[0], naux), buffer=work2)
                cderi_gpu = j3c.dot(c, out=cderi_gpu)
                if needs_recontraction:
                    cderi_gpu = recontract(batch_id, cderi_gpu, out=work1)

                p0, p1 = cderi_offsets[batch_id:batch_id+2]
                if host_scales is not None:
                    _pack_auxiliary_block(cderi_cpu, host_scales, boundary,
                                          cderi_gpu, int(p0))
                elif mapped_cpu and cderi_dtype == np.float64:
                    # TODO: async-write to host memory in another stream
                    err = libvhf_rys.transpose_write(
                        cderi_cpu.ctypes,
                        ctypes.cast(cderi_gpu.data.ptr, ctypes.c_void_p),
                        ctypes.c_int(naux), ctypes.c_int(cderi_npairs),
                        ctypes.c_int(p0), ctypes.c_int(p1),
                        ctypes.cast(cp.cuda.get_current_stream().ptr, ctypes.c_void_p))
                    if err != 0:
                        raise RuntimeError('transpose_write cderi_cpu failed')
                else:
                    if cderi_dtype != np.float64:
                        cderi_gpu = cderi_gpu.astype(cderi_dtype)
                    cderi_cpu[:, p0:p1] = cderi_gpu.get().T

        batch_iter = iter(range(num_batches))
        multi_gpu.run(proc, args=(batch_iter,), non_blocking=True)

        # Ensure data are fully written to host memory.
        multi_gpu.synchronize()
        cderi = [cderi_cpu[i*naux_per_device:(i+1)*naux_per_device]
                 for i in range(num_devices)]

    else:
        _is_sycl = bool(getattr(cp, '__gpu4pyscf_cupy_facade__', False))
        aux_coef_host = aux_coef_host_ret if aux_coef_host_ret is not None else (
            aux_coef.get() if (_is_sycl and num_devices > 1) else None)

        if _is_sycl and num_devices > 1:
            # Non-redundant multi-tile build: partition ao_pair batches across tiles
            # so each tile evaluates only 1/num_devices of int3c2e, contracts with
            # full aux_coef, and scatters each auxiliary shard via direct GPU-to-GPU
            # Xe-Link sycl_memcpy (avoiding host RAM bounce and CPU transposes).
            # Keep j3c.dot(c) in FP64 (aux_coef = L^-T is ill-conditioned) and cast
            # or block-quantize the well-conditioned cderi result afterward.
            use_f32_gemm = False
            gemm_dt = np.float64
            nblk_total = (cderi_npairs + 63) // 64
            if is_i16:
                from gpu4pyscf.lib.dpnp_helper import quantize_f64_to_i16_blk as _q_i16
            out_devs = []
            scale_devs = []
            c_devs = []
            eval_devs = []
            work_devs = []
            tmp_devs = []
            recontract_devs = []
            stage_devs = []
            stage_scale_devs = []
            bnd_blks = {}  # block_id -> np.ndarray(64, naux) float64 for batch-boundary blocks
            from gpu4pyscf.lib.dpnp_helper import (
                cast_transpose_f64_to_f32_into as _ct_f64_f32,
                copy_slice_f32_2d as _cp_f32_2d,
            )
            _use_trgemm = (
                tag == 'cd' and inv_lt is not None and
                isinstance(aux_sorting, slice)
            )
            inv_lt_host = inv_lt.get() if _use_trgemm else None
            sph_devs = []
            for d in range(num_devices):
                with cp.cuda.Device(d):
                    aux0 = naux_per_device * d
                    aux1 = min(naux, aux0 + naux_per_device)
                    naux_d = aux1 - aux0
                    if is_i16:
                        out_devs.append(cp.empty((naux_d, cderi_npairs), dtype=np.int16))
                        scale_devs.append(cp.empty((naux_d, nblk_total), dtype=np.float32))
                        max_blk_b = (cderi_batch_size + 63) // 64 + 1
                        stage_devs.append(cp.empty((max(1, naux_d), max_blk_b * 64), dtype=np.int16))
                        stage_scale_devs.append(cp.empty((max(1, naux_d), max_blk_b), dtype=np.float32))
                    elif cderi_dtype == np.float32:
                        out_devs.append(cp.empty((naux_d, cderi_npairs), dtype=np.float32))
                        scale_devs.append(None)
                        stage_devs.append(cp.empty((max(1, naux_d), cderi_batch_size), dtype=np.float32))
                        stage_scale_devs.append(None)
                    else:
                        out_devs.append(cp.empty((cderi_npairs, naux_d), dtype=np.float64))
                        scale_devs.append(None)
                        stage_devs.append(None)
                        stage_scale_devs.append(None)
                    if _use_trgemm:
                        c_devs.append(cp.asarray(inv_lt_host, dtype=np.float64, order='C'))
                        sph_devs.append(cp.empty(naux * batch_size, dtype=np.float64))
                    else:
                        c_devs.append(cp.asarray(aux_coef_host, dtype=gemm_dt, order='C'))
                        sph_devs.append(None)
                    if d == current_device:
                        eval_devs.append(eval_j3c)
                    else:
                        eval_devs.append(intopt.int3c2e_evaluator(
                            reorder_aux=not _is_sycl_build, clone_context=clone_context,
                            omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)[0])
                    work_devs.append(cp.empty(naux_sorted * batch_size))
                    tmp_devs.append(cp.empty(naux * batch_size, dtype=gemm_dt))
                    recontract_devs.append(
                        cp.empty(naux * cderi_batch_size) if needs_recontraction else None)

            for wave_start in range(0, num_batches, num_devices):
                wave_res = []
                for d in range(num_devices):
                    batch_id = wave_start + d
                    if batch_id >= num_batches:
                        continue
                    with cp.cuda.Device(d):
                        j3c = eval_devs[d](shl_pair_batch_id=batch_id, out=work_devs[d])
                        if _use_trgemm:
                            j3c_sph = auxmol.apply_CT_dot(j3c, axis=1, out=sph_devs[d])
                            res = _trgemm_p8(c_devs[d], j3c_sph, tmp_devs[d])
                        else:
                            res = ndarray((j3c.shape[0], naux), dtype=gemm_dt, buffer=tmp_devs[d])
                            j3c_in = j3c.astype(np.float32) if use_f32_gemm else j3c
                            res = j3c_in.dot(c_devs[d], out=res)
                        if needs_recontraction:
                            res = recontract(batch_id, res, out=recontract_devs[d])
                        p0, p1 = int(cderi_offsets[batch_id]), int(cderi_offsets[batch_id + 1])
                        aux0_d = naux_per_device * d
                        aux1_d = min(naux, aux0_d + naux_per_device)

                        if is_i16:
                            b_start = (p0 + 63) // 64
                            b_end = nblk_total if p1 == cderi_npairs else (p1 // 64)
                            if b_end < b_start:
                                b_end = b_start
                            nblk_int = b_end - b_start
                            # Defer boundary sliver D2H reads until after all tiles finish the wave
                            # so calling .get() on tile 0 never stalls launching tiles 1..N-1.
                            bnd_views = []
                            p_head_end = min(p1, b_start * 64)
                            if p_head_end > p0:
                                b_h = p0 // 64
                                bnd_views.append((b_h, p0 - b_h * 64, p_head_end - b_h * 64,
                                                  res[:p_head_end - p0].copy()))
                            p_tail_start = max(p_head_end, b_end * 64)
                            if p1 > p_tail_start:
                                b_t = p_tail_start // 64
                                bnd_views.append((b_t, p_tail_start - b_t * 64, p1 - b_t * 64,
                                                  res[p_tail_start - p0:p1 - p0].copy()))
                            # Quantize interior aligned blocks directly on source GPU d
                            if nblk_int > 0 and aux1_d > aux0_d:
                                _q_i16(out_devs[d], scale_devs[d], res, aux0_d, aux1_d - aux0_d,
                                       b_start, nblk_int, b_start * 64 - p0)
                            remote_slices = []
                            if nblk_int > 0:
                                q_len = min(b_end * 64, cderi_npairs) - b_start * 64
                                for dst in range(num_devices):
                                    if dst == d:
                                        continue
                                    aux0_s = naux_per_device * dst
                                    aux1_s = min(naux, aux0_s + naux_per_device)
                                    naux_s = aux1_s - aux0_s
                                    if naux_s <= 0:
                                        continue
                                    q_sl = cp.empty((naux_s, q_len), dtype=np.int16)
                                    sc_sl = cp.empty((naux_s, nblk_int), dtype=np.float32)
                                    _q_i16(q_sl, sc_sl, res, aux0_s, naux_s,
                                           0, nblk_int, b_start * 64 - p0)
                                    remote_slices.append((dst, (q_sl, sc_sl, b_start, nblk_int, b_start * 64, b_start * 64 + q_len)))
                            wave_res.append((d, p0, p1, remote_slices, bnd_views))
                        else:
                            if cderi_dtype == np.float32:
                                if res.dtype == np.float64:
                                    if aux1_d > aux0_d:
                                        _ct_f64_f32(out_devs[d], res, p0, aux0=aux0_d, naux_d=aux1_d - aux0_d)
                                else:
                                    if aux1_d > aux0_d:
                                        _cp_f32_2d(out_devs[d], cp.ascontiguousarray(res[:, aux0_d:aux1_d].T), p0)
                                remote_slices = []
                                for dst in range(num_devices):
                                    if dst == d:
                                        continue
                                    aux0_s = naux_per_device * dst
                                    aux1_s = min(naux, aux0_s + naux_per_device)
                                    if aux1_s <= aux0_s:
                                        continue
                                    if res.dtype == np.float64:
                                        sl = cp.empty((aux1_s - aux0_s, p1 - p0), dtype=np.float32)
                                        _ct_f64_f32(sl, res, 0, aux0=aux0_s, naux_d=aux1_s - aux0_s)
                                    else:
                                        sl = cp.ascontiguousarray(res[:, aux0_s:aux1_s].T)
                                    remote_slices.append((dst, sl))
                            else:
                                if aux1_d > aux0_d:
                                    out_devs[d][p0:p1] = res[:, aux0_d:aux1_d]
                                remote_slices = []
                                for dst in range(num_devices):
                                    if dst == d:
                                        continue
                                    aux0_s = naux_per_device * dst
                                    aux1_s = min(naux, aux0_s + naux_per_device)
                                    if aux1_s <= aux0_s:
                                        continue
                                    sl = cp.ascontiguousarray(res[:, aux0_s:aux1_s])
                                    remote_slices.append((dst, sl))
                            wave_res.append((d, p0, p1, remote_slices, None))

                # Ensure source tiles finish preparing remote slices before P2P reads
                for d, _p0, _p1, _rs, bnd_views in wave_res:
                    cp.cuda.Device(d).synchronize()
                    if bnd_views:
                        with cp.cuda.Device(d):
                            for b_idx, o0, o1, v_gpu in bnd_views:
                                arr = bnd_blks.setdefault(b_idx, np.zeros((64, naux), dtype=np.float64))
                                arr[o0:o1] = v_gpu.get()

                # Direct Xe-Link GPU-to-GPU scatter across tiles
                for d, p0, p1, remote_slices, _bv in wave_res:
                    n_p = p1 - p0
                    for dst, sl in remote_slices:
                        with cp.cuda.Device(dst):
                            if is_i16:
                                q_sl, sc_sl, b_st, nb_in, qp0, qp1 = sl
                                stg_q = ndarray(q_sl.shape, dtype=np.int16, buffer=stage_devs[dst])
                                stg_sc = ndarray(sc_sl.shape, dtype=np.float32, buffer=stage_scale_devs[dst])
                                cp.cuda.runtime.memcpy(
                                    stg_q.data.ptr, q_sl.data.ptr, q_sl.nbytes,
                                    cp.cuda.runtime.memcpyDeviceToDevice)
                                cp.cuda.runtime.memcpy(
                                    stg_sc.data.ptr, sc_sl.data.ptr, sc_sl.nbytes,
                                    cp.cuda.runtime.memcpyDeviceToDevice)
                                out_devs[dst][:, qp0:qp1] = stg_q
                                scale_devs[dst][:, b_st:b_st + nb_in] = stg_sc
                            elif cderi_dtype == np.float32:
                                stg_c = ndarray((sl.shape[0], n_p), dtype=np.float32, buffer=stage_devs[dst])
                                cp.cuda.runtime.memcpy(
                                    stg_c.data.ptr, sl.data.ptr, sl.nbytes,
                                    cp.cuda.runtime.memcpyDeviceToDevice)
                                _cp_f32_2d(out_devs[dst], stg_c, p0)
                            else:
                                dst_view = out_devs[dst][p0:p1]
                                cp.cuda.runtime.memcpy(
                                    dst_view.data.ptr, sl.data.ptr, sl.nbytes,
                                    cp.cuda.runtime.memcpyDeviceToDevice)
                # Ensure destination tiles finish reading remote_slices before next wave overwrites
                for dst in range(num_devices):
                    cp.cuda.Device(dst).synchronize()
                wave_res = None

            if is_i16 and bnd_blks:
                # Quantize the ~10-20 tiny batch-boundary 64-pair blocks on CPU (<1 ms)
                for b_id, blk_f64 in bnd_blks.items():
                    bp0 = b_id * 64
                    bp1 = min(bp0 + 64, cderi_npairs)
                    blen = bp1 - bp0
                    vals = blk_f64[:blen].T  # (naux, blen)
                    max_abs = np.max(np.abs(vals), axis=1)
                    sc_h = np.where(max_abs > 0.0, max_abs / 32767.0, 1.0).astype(np.float32)
                    inv_sc = np.where(max_abs > 0.0, 1.0 / sc_h.astype(np.float64), 0.0)
                    q_h = np.clip(np.rint(vals * inv_sc[:, None]), -32767, 32767).astype(np.int16)
                    for d in range(num_devices):
                        aux0_d = naux_per_device * d
                        aux1_d = min(naux, aux0_d + naux_per_device)
                        if aux1_d <= aux0_d:
                            continue
                        with cp.cuda.Device(d):
                            out_devs[d][:, bp0:bp1] = cp.asarray(q_h[aux0_d:aux1_d])
                            scale_devs[d][:, b_id] = cp.asarray(sc_h[aux0_d:aux1_d])

            c_devs = sph_devs = None
            eval_devs = work_devs = tmp_devs = recontract_devs = stage_devs = stage_scale_devs = None
            multi_gpu.synchronize()
            if is_i16:
                cderi = out_devs
                cderi_scales = scale_devs
            elif cderi_dtype == np.float32:
                cderi = out_devs
            else:
                cderi = [out.T for out in out_devs]
        else:
            scale_list = [None] * num_devices
            if is_i16:
                from gpu4pyscf.lib.dpnp_helper import quantize_f64_to_i16_blk as _q_i16
            _is_sycl_1 = bool(getattr(cp, '__gpu4pyscf_cupy_facade__', False))
            if _is_sycl_1:
                from gpu4pyscf.lib.dpnp_helper import (
                    cast_transpose_f64_to_f32_into as _ct_f64_f32,
                )
            _use_1t_trgemm = (
                _is_sycl_1 and num_devices == 1 and
                tag == 'cd' and inv_lt is not None and
                isinstance(aux_sorting, slice)
            )
            nblk_total = (cderi_npairs + 63) // 64
            def proc():
                device_id = cp.cuda.device.get_device_id()
                aux0 = naux_per_device * device_id
                aux1 = min(naux, aux0 + naux_per_device)
                naux_d = aux1 - aux0
                gemm_dt = np.float64
                if local is not None:
                    c = None  # The packed inverse is already on this device.
                elif _use_1t_trgemm:
                    c = cp.ascontiguousarray(inv_lt, dtype=np.float64)
                elif aux_coef_host is not None:
                    c = cp.asarray(aux_coef_host[:,aux0:aux1], dtype=gemm_dt, order='F')
                else:
                    c = cp.asarray(aux_coef[:,aux0:aux1], dtype=gemm_dt)

                _eval_j3c = eval_j3c
                if device_id != current_device:
                    _eval_j3c = intopt.int3c2e_evaluator(
                        reorder_aux=not _is_sycl_build, clone_context=clone_context,
                        omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)[0]

                if is_i16:
                    out = cp.empty((naux_d, cderi_npairs), dtype=np.int16)
                    out_sc = cp.empty((naux_d, nblk_total * groups), dtype=np.float32)
                    bnd_views_1t = []
                    boundary = None
                    if _is_sycl_1 and sparse_aux:
                        boundary = cp.empty((64, naux_d), dtype=np.float64)
                elif cderi_dtype == np.float32:
                    out = cp.empty((naux_d, cderi_npairs), dtype=np.float32)
                    out_sc = None
                else:
                    out = cp.empty((cderi_npairs, naux_d), dtype=np.float64)
                    out_sc = None
                work = cp.empty(naux_sorted * batch_size)
                trmm = None
                if local is not None:
                    project = local.project
                elif _use_1t_trgemm:
                    columns = None
                    if sparse_aux and num_batches >= 4:
                        if join_fp64:
                            try:
                                columns = _auxiliary_columns(auxmol)
                            except MemoryError:
                                pass
                            except cp.cuda.memory.OutOfMemoryError:
                                pass
                        else:
                            columns = _auxiliary_columns(auxmol)
                    if (join_fp64 and columns is not None and naux_d <= 2048
                            and (cderi_npairs - batch_size)*naux_d <= .10*word_avail):
                        spare = 8*int(word_avail) - int(cderi_bytes) - out.nbytes
                        room = min(4 << 20, max(0, spare // 8192))
                        if _joined_exchange_fit(
                                intopt, clone_context, ao_pair_offsets, _eval_j3c,
                                omega, lr_factor, sr_factor, columns, c, work, out, room):
                            return out.T
                    # Compact FP32 fits still whiten in FP64. In-place
                    # TRMM releases the second full spherical work panel.
                    compact = cderi_dtype == np.float32 and 256 <= mol.nao < 2048
                    trmm_min = 1024 if compact else 2048
                    if (columns is not None and trmm_min <= naux_d <= 16384
                            and not needs_recontraction and (is_i16 or cderi_dtype == np.float32)):
                        trmm = getattr(cp.cuda.cublas._onemkl(), 'onemkl_dtrmm_lower', None)
                    pitch = naux_d
                    if trmm is None and columns is not None and naux_d >= 2048 and naux_d % 64:
                        # Align the input strides and panel boundaries. Leave
                        # the result dense for the recontraction and packers.
                        padded = (naux_d + 63) // 64 * 64
                        extra = padded**2 + (padded - naux_d) * batch_size
                        if extra < .05 * word_avail:
                            c = cp.zeros((padded, padded), dtype=np.float64)
                            c[:naux_d, :naux_d] = inv_lt
                            pitch = padded
                    sph_buf = cp.empty((batch_size, pitch), dtype=np.float64)
                    if pitch > naux_d:
                        sph_buf[:, naux_d:] = 0.

                    def project(j3c, dest, columns=columns):
                        if columns is None:
                            sph = auxmol.apply_CT_dot(j3c, axis=1, out=sph_buf)
                        else:
                            sph = _apply_auxiliary_columns(columns, j3c, sph_buf)
                        if trmm is not None:
                            return _whiten_in_place(c, sph, trmm)
                        return _trgemm_p8(c, sph, dest, nout=naux_d)

                work2 = None
                if local is not None:
                    work2 = cp.empty((batch_size, naux_d), dtype=gemm_dt)
                elif trmm is None and (cderi_dtype == np.float32 or is_i16):
                    work2 = cp.empty(naux_d * batch_size, dtype=gemm_dt)
                if needs_recontraction:
                    work1 = cp.empty(naux_per_device * batch_size)
                    work_rec = cp.empty(naux_d * cderi_batch_size, dtype=gemm_dt) if is_i16 else None

                contracted = None
                if local is not None:
                    from gpu4pyscf.df import _contracted_fill
                    contracted = _contracted_fill.build(
                        local, intopt, clone_context, ao_pair_offsets, _eval_j3c,
                        omega, lr_factor, sr_factor)
                elif (_use_1t_trgemm and sparse_aux and columns is not None
                      and not needs_recontraction and cderi_dtype == np.float32
                      and 256 <= mol.nao < 2048 and naux_d <= 4096):
                    # Reuse the compact fit's spherical gather, inverse and
                    # batch schedule. Limit the optional index copy to a
                    # small fraction of the remaining memory estimate.
                    from gpu4pyscf.df import _contracted_fill
                    spare = (8*int(word_avail) - int(cderi_bytes) - sph_buf.nbytes)
                    room = min(4 << 20, max(0, spare // 8192))
                    contracted = _contracted_fill.build_compact(
                        intopt, clone_context, ao_pair_offsets, _eval_j3c,
                        omega, lr_factor, sr_factor, columns, project, room)
                for batch_id in range(num_batches):
                    if contracted is None:
                        j3c = _eval_j3c(batch_id, out=work)
                    else:
                        j3c, project = contracted(batch_id, work)
                    p0, p1 = int(cderi_offsets[batch_id]), int(cderi_offsets[batch_id+1])
                    if needs_recontraction:
                        if _use_1t_trgemm:
                            tmp = project(j3c, work1)
                        else:
                            tmp = ndarray((j3c.shape[0], naux_d), buffer=work1)
                            tmp = j3c.dot(c, out=tmp)
                        if is_i16:
                            rec = recontract(batch_id, tmp, out=work_rec)
                        elif cderi_dtype == np.float32:
                            rec = recontract(batch_id, tmp)
                            if _is_sycl_1:
                                _ct_f64_f32(out, rec, p0, aux0=0, naux_d=naux_d)
                            else:
                                out[:, p0:p1] = rec.astype(np.float32).T
                        else:
                            recontract(batch_id, tmp, out=out[p0:p1])
                    else:
                        if is_i16:
                            if local is not None or _use_1t_trgemm:
                                rec = project(j3c, work2)
                            else:
                                rec = ndarray((j3c.shape[0], naux_d), dtype=np.float64, buffer=work2)
                                j3c.dot(c, out=rec)
                        elif cderi_dtype == np.float32:
                            if _use_1t_trgemm:
                                tmp = project(j3c, work2)
                            else:
                                tmp = ndarray((j3c.shape[0], naux_d), dtype=np.float64, buffer=work2)
                                j3c.dot(c, out=tmp)
                            if _is_sycl_1:
                                _ct_f64_f32(out, tmp, p0, aux0=0, naux_d=naux_d)
                            else:
                                n_rows = tmp.shape[0]
                                for r0 in range(0, n_rows, 8192):
                                    r1 = min(r0 + 8192, n_rows)
                                    out[:, p0 + r0:p0 + r1] = tmp[r0:r1].astype(np.float32).T
                        else:
                            if _use_1t_trgemm:
                                project(j3c, out[p0:p1])
                            else:
                                j3c.dot(c, out=out[p0:p1])
                    if is_i16 and boundary is not None:
                        if local is None or not local.pack(out, out_sc, boundary, rec, p0):
                            _pack_auxiliary_block(out, out_sc, boundary, rec, p0)
                    elif is_i16:
                        b_start = (p0 + 63) // 64
                        b_end = nblk_total if p1 == cderi_npairs else (p1 // 64)
                        if b_end < b_start:
                            b_end = b_start
                        nblk_int = b_end - b_start
                        p_head_end = min(p1, b_start * 64)
                        if p_head_end > p0:
                            b_h = p0 // 64
                            bnd_views_1t.append((b_h, p0 - b_h * 64, p_head_end - b_h * 64,
                                                 rec[:p_head_end - p0].copy()))
                        p_tail_start = max(p_head_end, b_end * 64)
                        if p1 > p_tail_start:
                            b_t = p_tail_start // 64
                            bnd_views_1t.append((b_t, p_tail_start - b_t * 64, p1 - b_t * 64,
                                                 rec[p_tail_start - p0:p1 - p0].copy()))
                        if nblk_int > 0:
                            _q_i16(out, out_sc, rec, 0, naux_d,
                                   b_start, nblk_int, b_start * 64 - p0)
                if is_i16 and bnd_views_1t:
                    bnd_local = {}
                    for b_idx, o0, o1, v_gpu in bnd_views_1t:
                        arr = bnd_local.setdefault(b_idx, np.zeros((64, naux_d), dtype=np.float64))
                        arr[o0:o1] = v_gpu.get()
                    for b_id, blk_f64 in bnd_local.items():
                        bp0 = b_id * 64
                        bp1 = min(bp0 + 64, cderi_npairs)
                        blen = bp1 - bp0
                        vals = blk_f64.T.reshape(naux_d, groups, 64 // groups)
                        max_abs = np.max(np.abs(vals), axis=-1)
                        sc_h = np.where(max_abs > 0.0, max_abs / 32767.0, 1.0).astype(np.float32)
                        inv_sc = np.where(max_abs > 0.0, 1.0 / sc_h.astype(np.float64), 0.0)
                        q_h = np.rint(vals * inv_sc[:, :, None]).clip(-32767, 32767)
                        out[:, bp0:bp1] = cp.asarray(q_h.reshape(naux_d, 64)[:, :blen], dtype=np.int16)
                        out_sc[:, b_id * groups:(b_id + 1) * groups] = cp.asarray(sc_h)
                scale_list[device_id] = out_sc
                return out if (cderi_dtype == np.float32 or is_i16) else out.T

            cderi = multi_gpu.run(proc, non_blocking=True)
            if is_i16:
                cderi_scales = scale_list
    if return_aux_coef:
        return cderi, cderi_idx, (aux_coef if retain else aux_coef_host_ret), aux_sorting, cderi_scales
    return cderi, cderi_idx

def _joined_exchange_fit(opt, context, offsets, standard, omega, lr, sr,
                         columns, inv_lt, work, out, room):
    """Gather compact FP64 batches in pair order, then whiten once.

    Only the raw buffer shrinks. The spherical buffer and the returned
    tensor have the same dimensions as the unsplit fit. A batch that
    requires the general evaluator uses its ordinary column map.
    """
    from gpu4pyscf.df import _contracted_fill

    pairs, n = out.shape
    if (columns is None or len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != pairs
            or n != columns[1].shape[1] or inv_lt.shape != (n, n)
            or int(np.max(np.diff(offsets))) * opt.auxmol.nao > work.size):
        return False

    def gather(raw, dest, source):
        return _apply_auxiliary_columns(source, raw, dest)

    evaluate = _contracted_fill.build_compact(
        opt, context, offsets, standard, omega, lr, sr, columns, gather, room)
    if evaluate is None:
        return False
    try:
        sph = cp.empty((pairs, n), dtype=np.float64)
    except MemoryError:
        return False
    except cp.cuda.memory.OutOfMemoryError:
        return False
    for batch, (first, last) in enumerate(zip(offsets, offsets[1:])):
        block, apply = evaluate(batch, work)
        apply(block, sph[int(first):int(last)])
    _trgemm_p8(inv_lt, sph, out, nout=n)
    return True


def _auxiliary_columns(auxmol):
    """Build a sparse right transform for a singly segmented auxiliary basis."""
    from pyscf.gto import NPRIM_OF
    from gpu4pyscf.gto.mole import PTR_PBAS_IDX
    from gpu4pyscf.lib.dpnp_helper import libdpnp_helper

    kernel = getattr(libdpnp_helper, 'sycl_aux_columns', None)
    bas = auxmol.recontract_bas
    if kernel is None or not len(bas) or np.any(bas[:, NPRIM_OF] != 1):
        return None

    # Each output column belongs to exactly one Cartesian input shell.
    # Probe all shells simultaneously, once per within-shell component.
    # This preserves the basis normalization used by the general transform.
    p = auxmol.p_ao_loc
    sizes = np.diff(p)
    probes = np.zeros((sizes.max(), p[-1]))
    cols = np.arange(p[-1])
    probes[cols - np.repeat(p[:-1], sizes), cols] = 1.
    w = auxmol.mat_dot_C(cp.asarray(probes)).get()
    shell = auxmol.recontraction_idx[bas[:, PTR_PBAS_IDX]]
    starts = np.repeat(p[shell], np.diff(auxmol.c_ao_loc.get()))
    i, j = np.nonzero(w.T)
    counts = np.bincount(i, minlength=w.shape[1])
    slot = np.arange(len(i)) - np.repeat(counts.cumsum() - counts, counts)
    index = np.full((counts.max(), w.shape[1]), -1, dtype=np.int32)
    coeff = np.zeros(index.shape)
    index[slot, i] = starts[i] + j
    coeff[slot, i] = w[j, i]
    return kernel, cp.asarray(index), cp.asarray(coeff)


def _apply_auxiliary_columns(columns, mat, dest):
    """Write the unpadded columns, preserving any zero padding in dest."""
    kernel, index, coeff = columns
    rows, np_ao = mat.shape
    width, nc = index.shape
    assert dest.shape[0] >= rows and dest.shape[1] >= nc
    assert mat.flags.c_contiguous and dest.flags.c_contiguous
    assert mat.dtype == dest.dtype == np.float64
    err = kernel(ctypes.c_void_p(dest.data.ptr), ctypes.c_void_p(mat.data.ptr),
                 ctypes.c_void_p(index.data.ptr), ctypes.c_void_p(coeff.data.ptr),
                 ctypes.c_int(width), ctypes.c_int(np_ao), ctypes.c_int(nc),
                 ctypes.c_int(rows), ctypes.c_int(dest.shape[1]),
                 ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
    if err:
        raise RuntimeError('SYCL auxiliary basis transform failed')
    return dest[:rows]


def _whiten_in_place(inv_lt, sph, trmm):
    """Apply the inverse Cholesky factor to a contiguous panel of AO pairs."""
    nrows, naux = sph.shape
    assert inv_lt.shape == (naux, naux)
    assert inv_lt.dtype == sph.dtype == np.float64
    assert inv_lt.flags.c_contiguous and sph.flags.c_contiguous
    # Very short panels are cheaper to handle with the existing products.
    if nrows < 512:
        return _trgemm_p8(inv_lt, sph, cp.empty_like(sph))
    err = trmm(naux, nrows, int(inv_lt.data.ptr), naux, int(sph.data.ptr), naux)
    if err:
        raise RuntimeError('SYCL triangular integral transform failed')
    return sph


def _trgemm_p8(inv_lt, j3c_sph, out_buf, panels=8, nout=None):
    '''Exact FP64 block-triangular GEMM: j3c_sph (n_p, naux) @ inv_lt (naux, naux, upper tri).

    In column-major layout, inv_lt is lower triangular (naux, naux) so strip c0:c1
    only multiplies rows 0:c1 of j3c_sph^T, cutting FLOPs nearly in half at full DGEMM peak.
    '''
    n_p, naux = j3c_sph.shape
    if nout is None:
        nout = naux
    res = ndarray((n_p, nout), dtype=np.float64, buffer=out_buf)
    mkl = cp.cuda.cublas._onemkl()
    step = max(64, (naux + panels - 1) // panels)
    a_base = int(inv_lt.data.ptr)
    b_ptr = int(j3c_sph.data.ptr)
    c_base = int(res.data.ptr)
    for c0 in range(0, nout, step):
        c1 = min(c0 + step, naux)
        nc = min(c1, nout) - c0
        mkl.onemkl_dgemm(0, 0, nc, n_p, c1, 1.0,
                         a_base + c0 * 8, naux,
                         b_ptr, naux,
                         0.0, c_base + c0 * 8, nout)
    return res


def _decompose_j2c(auxmol, aux_sorting=None,
                   omega=None, lr_factor=None, sr_factor=None,
                   return_inv_lt=False, verify_metric=False):
    j2c = int3c2e_bdiv.int2c2e(auxmol, omega=omega, lr_factor=lr_factor,
                               sr_factor=sr_factor)
    inv_lt = None
    if verify_metric:
        from gpu4pyscf.df import _metric_factor
        factor = _metric_factor.cholesky
        failure = _metric_factor.NotPositiveDefinite
    else:
        factor, failure = cholesky, RuntimeError
    try:
        cd_low = factor(j2c)
        if return_inv_lt:
            naux = j2c.shape[0]
            inv_lt = cp.ascontiguousarray(
                solve_triangular(cd_low, cp.eye(naux), lower=True, overwrite_b=True).T)
            aux_coef = auxmol.apply_C_dot(inv_lt, axis=0)
        else:
            aux_coef = auxmol.ctr_coeff
            aux_coef = solve_triangular(
                cd_low, aux_coef.T, lower=True, overwrite_b=True).T
        tag = 'cd'
    except failure:
        w, v = _metric_factor.eigh(j2c) if verify_metric else eigh_std(j2c)
        idx = cp.where(w > LINEAR_DEP_THR)[0]
        logger.debug1(auxmol, 'discard %d small eigenvectors for auxiliary dimension',
                      w.size - len(idx))
        v = v[:,idx] / cp.sqrt(w[idx])
        aux_coef = auxmol.apply_C_dot(v, axis=0)
        tag = 'ed'

    if aux_sorting is not None and not isinstance(aux_sorting, slice):
        aux_coef, tmp = cp.empty_like(aux_coef), aux_coef
        aux_coef[aux_sorting] = tmp
    if return_inv_lt:
        return aux_coef, tag, inv_lt
    return aux_coef, tag
