"""The Meniscus estimator, for AnnData (in-memory & backed), scipy.sparse, sample_key vs batch_key, and save/load."""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import pathlib
import warnings
from collections.abc import Mapping
from typing import Any, Iterator
import numpy as np
import scipy.sparse as sp
import torch

from . import __version__
from ._matrix import CompactCSR, RowBlockMatrix, build_group_order, release_memory, validate_sparse_data
from ._directmark import _compile_frozen_query, directmark_rate_svd, project_directmark_frozen
from ._flow import fit_acquisition_flow, project_acquisition_flow_frozen
from ._spectral import (
    resolve_device,
    estimate_batch_pcr_factor,
    refine_conditional_sample_pcr_factor,
    anscombe_nb_svd,
    project_anscombe_nb_frozen,
    estimate_conditional_eb_dispersion_streamed,
)
from ._ambient import ENOUGH, decontaminate_ambient_spike_slab_streamed, empties_from_profile, sorted_droplets, summarise_empties
from ._doublet import score_doublets_nb_pu, gpu_batched_knn, build_ivf_index, _row_median
from ._occupancy import estimate_sample_occupancy_blocks
from ._alignment import fast_kmeans_anchors, micro_states, batch_unique_safe_align, project_align_known_batches
from ._denoising import _cuda_deterministic_scope, denoise_adaptive_manifold_eb, denoise_adaptive_manifold_eb_iter
from ._io_10x import is_10x_source, read_10x
from ._parallel import budgeted, thread_budget
from ._pbx import PbxReader, _dedup_names, is_pbx_source, read_pbx


def _row_fp_col_weights(n_vars: int) -> np.ndarray:
    """Deterministic integer column weights in [1, 997] for exact chunk-invariant row fingerprinting."""
    return (1 + ((np.arange(n_vars, dtype=np.uint64) * np.uint64(2654435761)) % np.uint64(997))).astype(np.float64)


def _fingerprint_from_row_vecs(
    n_obs: int,
    n_vars: int,
    nnz: int,
    row_totals: np.ndarray,
    row_colw: np.ndarray,
) -> list:
    """Build exact chunk-invariant row-order fingerprint from per-row totals and column-weighted sums."""
    h = hashlib.blake2b(digest_size=16)
    h.update(np.ascontiguousarray(row_totals, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(row_colw, dtype=np.float64).tobytes())
    return [int(n_obs), int(n_vars), int(nnz), h.hexdigest()]


def _csr_row_fingerprint(X_csr: sp.csr_matrix, row_totals: np.ndarray | None = None) -> list:
    """O(nnz) row-order fingerprint (row totals + integer column-weighted row sums) invariant to chunking."""
    N_r, G_r = int(X_csr.shape[0]), int(X_csr.shape[1])
    nnz_r = int(X_csr.nnz)
    rt = (
        np.asarray(X_csr.sum(axis=1), dtype=np.float64).ravel()
        if row_totals is None
        else np.asarray(row_totals, dtype=np.float64).ravel()
    )
    col_w = _row_fp_col_weights(G_r)
    rw = np.empty(N_r, dtype=np.float64)
    for s0 in range(0, N_r, 4096):
        e0 = min(N_r, s0 + 4096)
        rw[s0:e0] = np.asarray(X_csr[s0:e0].dot(col_w), dtype=np.float64).ravel()
    return _fingerprint_from_row_vecs(N_r, G_r, nnz_r, rt, rw)


def _is_anndata(obj: Any) -> bool:
    return hasattr(obj, "X") and hasattr(obj, "obs") and hasattr(obj, "var") and hasattr(obj, "obsm")


def _is_h5ad_path(obj: Any) -> bool:
    return isinstance(obj, (str, os.PathLike)) and os.fspath(obj).lower().endswith(".h5ad")


def _take_raw(adata: Any, layer: str | None) -> tuple[Any, str | None]:
    """``layer="raw"`` means ``.raw``, unless a layer has that name: it becomes an AnnData of its own, with its genes, whose X is meant (None)."""
    if layer != "raw" or "raw" in adata.layers:
        return adata, layer
    if adata.raw is None:
        raise KeyError("layer='raw': the AnnData has neither a layer of that name nor a .raw attribute.")
    return adata.raw.to_adata(), None


def _is_scaled(X: Any) -> bool:
    """Whether there are negative values at the beginning, as after ``scanpy.pp.scale``.  X: a matrix, or a sparse one in a file."""
    first = X["data"][:65_536] if hasattr(X, "keys") else X.data[:65_536] if sp.issparse(X) else np.asarray(X[:64])
    return first.size > 0 and first.dtype.kind in "fi" and bool((first < 0).any())


def _coerce_input(data: Any, layer: str | None = None) -> tuple[Any, bool]:
    """Load ``.pbx`` (local path, HTTP(S) URL, or PbxReader), ``.h5ad`` path, or Cell Ranger folder or ``.h5`` path seamlessly.

    If X is scaled, in an ``.h5ad`` file or an AnnData in memory, the counts of its ``raw`` are taken instead, with a warning."""
    if is_pbx_source(data):
        try:
            return read_pbx(data, as_anndata=True), True
        except ImportError:
            if isinstance(data, PbxReader):
                return data.read_counts_csr(), True
            with PbxReader(data) as reader:
                return reader.read_counts_csr(), True
    if _is_h5ad_path(data):
        try:
            import anndata as ad
        except ImportError as exc:
            raise ImportError(
                "Reading '.h5ad' paths directly requires optional dependency 'anndata'; "
                "install 'meniscus-sc[anndata]'."
            ) from exc
        adata = ad.read_h5ad(os.fspath(data))
        if layer is None and adata.raw is not None and adata.X is not None and _is_scaled(adata.X):
            _warn_scaled()
            adata = adata.raw.to_adata()
        return adata, True
    if is_10x_source(data):
        return read_10x(data), True
    if layer is None and _is_anndata(data) and getattr(data, "raw", None) is not None and not getattr(data, "isbacked", False) and data.X is not None and _is_scaled(data.X):
        _warn_scaled()
        return data.raw.to_adata(), True
    return data, False


def _warn_scaled() -> None:
    warnings.warn("X has negative values (scaled expression): the counts in raw.X are used instead, and the result is an AnnData of its own with the genes of raw.", UserWarning, stacklevel=5)


def _open_large_h5ad(path: str, layer: str | None, sample_key: str | None) -> tuple[Any, CompactCSR, np.ndarray | None] | None:
    """A large ``.h5ad`` file whose counts are packed while they are read: its AnnData, the counts, and the order of the cells in them (None: as in the file).

    The AnnData has everything that the file has. Its matrices (X, layers, raw) are read from the file when they are used, as
    of a backed one; only the packed counts are in memory. None if the counts are not large, or not whole numbers stored
    sparse: such a file is read as usual.
    """
    try:
        import anndata as ad
        import h5py
        try:
            from anndata.io import read_elem, sparse_dataset
        except ImportError:
            from anndata.experimental import read_elem, sparse_dataset
    except ImportError:
        return None
    lazy = lambda g: sparse_dataset(g) if isinstance(g, h5py.Group) else g
    f = h5py.File(path, "r")
    kept = False
    try:
        if "X" not in f or any("encoding-type" not in f[k].attrs for k in ("obs", "var") if k in f):          # written by an old anndata
            return None
        where = "X" if layer is None else f"layers/{layer}"
        scaled = layer is None and "raw/X" in f and _is_scaled(f["X"])
        if scaled or (layer == "raw" and where not in f):
            where = "raw/X"
        group = f.get(where)
        if not isinstance(group, h5py.Group) or "data" not in group or group["data"].shape[0] < _LARGE:
            return None
        obs = read_elem(f["obs"])
        order = None
        if sample_key is not None and sample_key in obs.columns:
            samples = _normalize_batch_idx(_labels(obs, sample_key, "sample_key"), len(obs))
            if samples.max() > 0:
                order = build_group_order(samples, int(samples.max()) + 1)[0]
        counts = CompactCSR.from_h5_group(group, order)
        if counts is None:
            return None
        if scaled:
            _warn_scaled()
        several = lambda key, read=read_elem: {name: read(f[key][name]) for name in f[key]} if key in f else {}
        parts = dict(obs=obs, obsm=several("obsm"), obsp=several("obsp"), uns=read_elem(f["uns"]) if "uns" in f else {}, X=lazy(group))
        if where == "raw/X":
            parts |= dict(var=read_elem(f["raw/var"]), varm=several("raw/varm"))
        else:
            parts |= dict(X=lazy(f["X"]), var=read_elem(f["var"]), varm=several("varm"), varp=several("varp"), layers=several("layers", lazy))
            if "raw/X" in f:
                parts["raw"] = dict(X=lazy(f["raw/X"]), var=read_elem(f["raw/var"]), varm=several("raw/varm"))
        adata = ad.AnnData(**parts)
        kept = True
        return adata, counts, order
    finally:
        if not kept:
            f.close()


_LARGE = 60_000_000              # nonzeros of an .h5ad file from which on its counts are packed as they are read


def _align_query_anndata_genes(adata_q: Any, var_names_ref: np.ndarray | None, var_ids_ref: np.ndarray | None) -> Any:
    """Align a path-loaded query AnnData strictly by unique gene ID first, else unique gene name (never raw column index)."""
    if var_names_ref is None:
        return adata_q
    ref_names_list = var_names_ref.tolist()
    if var_ids_ref is not None and "gene_id" in adata_q.var.columns:
        ref_ids_list = var_ids_ref.tolist()
        q_ids = np.asarray(adata_q.var["gene_id"].astype(str), dtype=str)
        if len(set(ref_ids_list)) == var_ids_ref.size:
            if np.array_equal(q_ids, var_ids_ref) and np.array_equal(np.asarray(adata_q.var_names, dtype=str), var_names_ref):
                return adata_q
            id_pos = {g: i for i, g in enumerate(q_ids.tolist())}
            if len(id_pos) == q_ids.size and all(g in id_pos for g in ref_ids_list):
                perm = [id_pos[g] for g in ref_ids_list]
                aligned = adata_q[:, perm].copy()
                aligned.var_names = list(var_names_ref)
                return aligned
    q_names = np.asarray(adata_q.var_names, dtype=str)
    if np.array_equal(q_names, var_names_ref):
        return adata_q
    if len(set(ref_names_list)) == var_names_ref.size:
        # Reject reordered queries whose raw gene symbols are duplicated (unresolvable without unique gene_id)
        if "gene_name" in adata_q.var.columns:
            raw_q = adata_q.var["gene_name"].astype(str).tolist()
            if len(set(raw_q)) != len(raw_q):
                raise ValueError("Query genes contain duplicate gene_name symbols without unique gene_id; align genes first.")
        name_pos = {g: i for i, g in enumerate(q_names.tolist())}
        if len(name_pos) == q_names.size and all(g in name_pos for g in ref_names_list):
            perm = [name_pos[g] for g in ref_names_list]
            return adata_q[:, perm].copy()
    raise ValueError("Query genes do not match fit_transform gene names or IDs; align genes first.")


def _is_backed_matrix(X: Any) -> bool:
    """Detect out-of-core HDF5 / backed AnnData sparse/dense datasets."""
    return not sp.issparse(X) and not isinstance(X, np.ndarray) and hasattr(X, "shape") and hasattr(X, "__getitem__")


def _warn_if_non_integer(sample_vals: np.ndarray) -> None:
    """Emit a single clear UserWarning if input contains fractional entries or is strictly binary 0/1."""
    if sample_vals.size == 0:
        return
    n_tot = int(sample_vals.size)
    n_non_int = 0
    n_nz = 0
    all_ones = True
    max_val = 0.0
    chunk = 4_000_000
    for s0 in range(0, n_tot, chunk):
        sub = sample_vals[s0 : min(n_tot, s0 + chunk)]
        nz = sub[sub > 0.0]
        if nz.size == 0:
            continue
        n_nz += int(nz.size)
        n_non_int += int(np.count_nonzero(np.abs(nz - np.rint(nz)) > 1e-4))
        c_max = float(nz.max())
        if c_max > max_val:
            max_val = c_max
        if all_ones and (c_max != 1.0 or float(nz.min()) != 1.0):
            all_ones = False
    if n_nz == 0:
        return
    if n_non_int > 0:
        frac_non_int = float(n_non_int) / float(n_nz)
        warnings.warn(
            f"Input matrix contains fractional entries ({100.0 * frac_non_int:.2f}% non-integer; "
            f"max={max_val:.3g}). Meniscus count physics expects raw non-negative molecule counts.",
            UserWarning,
            stacklevel=3,
        )
    elif all_ones:
        warnings.warn(
            "Input matrix appears strictly binary (all nonzero entries equal 1). "
            "Meniscus count physics expects raw non-negative molecule counts.",
            UserWarning,
            stacklevel=3,
        )


def _u32_to_dyadic(k: int) -> int:
    e, f = divmod(int(k), 1 << 23)
    return f if not e else ((1 << 23) + f) << (e - 1)


def _near_div_even(a: int, t: int) -> int:
    q, r = divmod(a, t)
    return q + int(2 * r > t or (2 * r == t and q % 2 == 1))


def _check_f32_quantum(b: list[int], p: list[int], h: int, ulp0: int) -> tuple[bool, list[int]]:
    """Verify exact IEEE-754 binary32 rounding-interval intersection for an identifiable quantum h."""
    # Exact binary32 identifiability guard: reject ULP-scale collisions where consecutive floats
    # trivially divide every larger float (e.g., 1-ULP birthday collisions in fractional EM counts).
    if h <= 8 * ulp0 or p[0] > h * (1 << 16) or p[-1] > h * (1 << 20):
        return False, []
    m = [_near_div_even(y, h) for y in p]
    a, c, d = 0, 1, 1
    b1: int | None = None
    left = right = True
    for k, y, t in zip(b, p, m):
        if k <= 0 or t < 1:
            return False, []
        even = (k % 2 == 0)
        lo = y + _u32_to_dyadic(k - 1)
        hi = y + _u32_to_dyadic(k + 1)
        ch = lo * c - a * t
        if ch > 0:
            a, c, left = lo, t, even
        elif ch == 0:
            left = left and even
        ch = (hi * d - b1 * t) if b1 is not None else -1
        if ch < 0:
            b1, d, right = hi, t, even
        elif ch == 0:
            right = right and even
    assert b1 is not None
    delta = b1 * c - a * d
    return (delta > 0) or (delta == 0 and left and right), m


def _certify_f32_row_bits(bits_u32: np.ndarray) -> tuple[bool, list[int]]:
    """Exact zero-tolerance IEEE-754 binary32 rounding-interval intersection for a linear-scaled integer row.

    Candidates are derived strictly from the low-count regime (``p[0]``, low-count gaps with
    ``p[j] <= 8 * p[0]``, and small exact divisors ``p[0] // d`` for ``d in (2, 3, 4)``) and tested
    in descending order of ``h`` under IEEE-754 identifiability bounds, preventing both 1-ULP dyadic
    false positives on fractional-EM matrices and high-count ULP drift on deep Smart-seq cells.
    """
    b = [int(x) for x in bits_u32.tolist()]
    if b[0] <= 0:
        return False, []
    p = [_u32_to_dyadic(k) for k in b]
    p0 = p[0]
    ulp0 = p0 - _u32_to_dyadic(b[0] - 1)
    cands: set[int] = {p0}
    hi_small = 8 * p0
    for prev, cur in zip(p, p[1:]):
        if cur > hi_small:
            break
        diff = cur - prev
        if diff > 8 * ulp0:
            cands.add(diff)
    for div in (2, 3, 4):
        hd = p0 // div
        if hd > 8 * ulp0:
            cands.add(hd)
    for h in sorted(cands, reverse=True):
        ok, mults = _check_f32_quantum(b, p, h, ulp0)
        if ok:
            return True, mults
    return False, []


def _recover_linear_f32_counts(X: sp.csr_matrix) -> tuple[sp.csr_matrix, bool]:
    """Invert exact per-cell binary32 linear scaling (e.g. unlogged normalize_total) back to integer counts.

    Triggers strictly when the matrix contains non-integer float32 values AND 100% of rows with >= 2
    distinct positive values certify under IEEE-754 identifiable binary32 rounding intervals. Leaves
    raw integer counts, log1p matrices, binary 0/1 matrices, and fractional EM counts untouched.
    """
    if X.nnz == 0 or not np.issubdtype(X.dtype, np.floating):
        return X, False
    d32 = X.data.astype(np.float32, copy=False)
    if np.array_equal(d32, np.rint(d32)):
        return X, False
    if X.dtype != np.float32 and not np.array_equal(X.data, d32.astype(X.dtype)):
        return X, False
    indptr = X.indptr
    u32 = d32.view(np.uint32)
    n_rows = X.shape[0]
    n_multi = 0
    row_maps: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for i in range(n_rows):
        a, b = int(indptr[i]), int(indptr[i + 1])
        if b <= a:
            continue
        lv = np.unique(u32[a:b])
        if lv.size < 2:
            continue
        n_multi += 1
        ok, mults = _certify_f32_row_bits(lv)
        if not ok:
            return X, False
        row_maps[i] = (lv, np.asarray(mults, dtype=np.float32))
    if n_multi == 0:
        return X, False
    out_data = np.ones(X.nnz, dtype=np.float32)
    row_scale = np.ones(n_rows, dtype=np.float32)
    for i in range(n_rows):
        a, b = int(indptr[i]), int(indptr[i + 1])
        if b <= a:
            continue
        if i in row_maps:
            lv, mults = row_maps[i]
            m_row = mults[np.searchsorted(lv, u32[a:b])]
            out_data[a:b] = m_row
            row_scale[i] = float(d32[a:b].astype(np.float64).sum() / max(float(m_row.astype(np.float64).sum()), 1.0))
        else:
            row_scale[i] = float(d32[a])
    X_rec = sp.csr_matrix((out_data, X.indices.copy(), X.indptr.copy()), shape=X.shape)
    X_rec._meniscus_linear_row_scale = row_scale  # exact per-row scale to restore caller units on output
    return X_rec, True


def _certify_log1p_f32_row_bits(bits_u32: np.ndarray) -> tuple[bool, np.ndarray | None]:
    """Exact IEEE-754 binary32 expm1 rounding-interval certification with ULP-identifiability birthday guard."""
    yf = bits_u32.view(np.float32)
    max_log = 20.0
    if yf[0] <= 0.0 or float(yf[-1]) > max_log:
        return False, None
    y64 = yf.astype(np.float64)
    y_prev = np.nextafter(yf, np.float32(0.0)).astype(np.float64)
    y_next = np.nextafter(yf, np.float32(np.inf)).astype(np.float64)
    eps32 = float(np.finfo(np.float32).eps)
    lo = np.expm1(np.maximum(y64 - 2.0 * (y64 - y_prev), 0.0)) / (1.0 + 2.0 * eps32)
    hi = np.expm1(y64 + 2.0 * (y_next - y64)) / (1.0 - 2.0 * eps32)
    vm = np.expm1(y64)
    hw = 0.5 * (hi - lo)
    ulp0 = float(hw[0])
    if ulp0 <= 0.0:
        return False, None
    v0 = float(vm[0])
    cands = [v0]
    hi_small = 8.0 * v0
    for k in range(1, len(vm)):
        if vm[k] > hi_small:
            break
        diff = float(vm[k] - vm[k - 1])
        if diff > 8.0 * float(hw[k] + hw[k - 1]):
            cands.append(diff)
    for div in (2, 3, 4):
        hd = v0 / float(div)
        if hd > 8.0 * ulp0:
            cands.append(hd)
    max_w = float(np.max(hi - lo))
    for u in sorted(cands, reverse=True):
        if u <= 8.0 * ulp0 or v0 > u * float(1 << 16) or float(vm[-1]) > u * float(1 << 20):
            continue
        if max_w >= 0.5 * u:
            continue
        m = np.rint(vm / u)
        if float(m[0]) < 1.0:
            continue
        u_lo = float(np.max(lo / m))
        u_hi = float(np.min(hi / m))
        if u_lo <= u_hi:
            u_mid = 0.5 * (u_lo + u_hi)
            if np.array_equal(m, np.rint(vm / u_mid)):
                return True, m.astype(np.float32)
    return False, None


def _recover_log1p_f32_counts(X: sp.csr_matrix) -> tuple[sp.csr_matrix | None, bool]:
    """Invert certified per-cell binary32 log1p(s_i * count) back to exact integer counts (for rank, geometry and doublets; soup is not removed from log values)."""
    if X.nnz == 0 or not np.issubdtype(X.dtype, np.floating):
        return None, False
    d32 = X.data.astype(np.float32, copy=False)
    max_log = 20.0
    if float(d32.max()) > max_log or np.array_equal(d32, np.rint(d32)):
        return None, False
    if X.dtype != np.float32 and not np.array_equal(X.data, d32.astype(X.dtype)):
        return None, False
    indptr = X.indptr
    u32 = d32.view(np.uint32)
    n_rows = X.shape[0]
    n_multi = 0
    row_maps: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for i in range(n_rows):
        a, b = int(indptr[i]), int(indptr[i + 1])
        if b <= a:
            continue
        lv = np.unique(u32[a:b])
        if lv.size < 2:
            continue
        n_multi += 1
        ok, mults = _certify_log1p_f32_row_bits(lv)
        if not ok or mults is None:
            return None, False
        row_maps[i] = (lv, mults)
    if n_multi == 0:
        return None, False
    out_data = np.ones(X.nnz, dtype=np.float32)
    for i, (lv, mults) in row_maps.items():
        a, b = int(indptr[i]), int(indptr[i + 1])
        out_data[a:b] = mults[np.searchsorted(lv, u32[a:b])]
    return sp.csr_matrix((out_data, X.indices, X.indptr), shape=X.shape), True


def _maybe_recover_or_warn_counts(X_csr: sp.csr_matrix, *, warn: bool = True) -> sp.csr_matrix:
    """Recover exact integer counts from float32 linear normalization (e.g. unlogged normalize_total), else warn."""
    X_rec, recovered = _recover_linear_f32_counts(X_csr)
    if recovered:
        if warn:
            warnings.warn(
                "Input contains non-integer float32 values matching exact per-cell linear normalization "
                "(e.g. unlogged normalize_total); recovered exact integer molecule counts via binary32 rounding intervals.",
                UserWarning,
                stacklevel=4,
            )
        return X_rec
    X_lrec, log_recovered = _recover_log1p_f32_counts(X_csr)
    if warn:
        _warn_if_non_integer(X_csr.data)
    if log_recovered and X_lrec is not None:
        X_wrap = sp.csr_matrix((X_csr.data, X_csr.indices, X_csr.indptr), shape=X_csr.shape, copy=False)
        X_wrap.has_sorted_indices = X_csr.has_sorted_indices
        X_wrap._meniscus_log1p_mol_csr = X_lrec
        return X_wrap
    return X_csr


def _to_clean_csr(X: Any, check_non_int: bool = False, *, recover_linear: bool = True) -> sp.csr_matrix:
    """Convert in-memory matrix to clean float32 CSR without redundant full copies when already clean."""
    if (X if sp.issparse(X) else (X := np.asarray(X))).ndim != 2:
        raise ValueError(f"The count matrix must have two dimensions, cells and genes; got shape {X.shape}.")
    if sp.issparse(X):
        if X.format in ("coo", "csr", "csc", "bsr"):                           # before entries of one place are added up, which may hide a negative one
            validate_sparse_data(X.data)
        if sp.isspmatrix_csr(X) and X.dtype == np.float32 and X.has_canonical_format:
            X_out = X
            if X_out.nnz > 0 and float(X_out.data.min()) == 0.0:
                X_out = X_out.copy()
                X_out.eliminate_zeros()
            if check_non_int or recover_linear:
                X_out = _maybe_recover_or_warn_counts(X_out, warn=check_non_int)
            return X_out
        X_csr = X.tocsr().astype(np.float32, copy=True)
        X_csr.sum_duplicates()
    else:
        tiles = []
        for a in range(0, max(len(X), 1), 8192):                               # tile by tile: no second dense copy
            tile = np.asarray(X[a:a + 8192], dtype=np.float32)
            validate_sparse_data(tile)
            tiles.append(sp.csr_matrix(tile))
        X_csr = tiles[0] if len(tiles) == 1 else sp.vstack(tiles, format="csr")
    validate_sparse_data(X_csr.data)
    X_csr.eliminate_zeros()
    if max(X_csr.shape[1], X_csr.nnz) <= np.iinfo(np.int32).max:
        X_csr.indices, X_csr.indptr = X_csr.indices.astype(np.int32, copy=False), X_csr.indptr.astype(np.int32, copy=False)
    if check_non_int or recover_linear:
        X_csr = _maybe_recover_or_warn_counts(X_csr, warn=check_non_int)
    return X_csr

_NON_REAL_OBS_TYPES = (
    bool, np.bool_, complex, np.complexfloating,
    datetime.date, datetime.timedelta, np.datetime64, np.timedelta64,
)


def _backed_maybe_recover_linear(X_in: Any, *, warn: bool = False) -> tuple[Any, bool]:
    """If a backed matrix passes binary32 linear-quantum certification on its leading slice, recover full CSR."""
    n_tot = int(X_in.shape[0])
    if n_tot == 0:
        return X_in, False
    probe = _to_clean_csr(X_in[: min(n_tot, 256)], check_non_int=False, recover_linear=False)
    _, ok_probe = _recover_linear_f32_counts(probe)
    _, ok_lprobe = (None, False) if ok_probe else _recover_log1p_f32_counts(probe)
    if not (ok_probe or ok_lprobe):
        return X_in, False
    full_csr = _backed_to_clean_csr(X_in)
    if getattr(full_csr, "_meniscus_linear_row_scale", None) is not None:
        if warn:
            warnings.warn(
                "Input contains non-integer float32 values matching exact per-cell linear normalization "
                "(e.g. unlogged normalize_total); recovered exact integer molecule counts via binary32 rounding intervals.",
                UserWarning,
                stacklevel=3,
            )
        return full_csr, True
    if getattr(full_csr, "_meniscus_log1p_mol_csr", None) is not None:
        if warn:
            _warn_if_non_integer(full_csr.data)
        return full_csr, True
    return X_in, False


def _backed_to_clean_csr(X: Any, chunk_rows: int = 32_768) -> sp.csr_matrix:
    """Materialize a backed HDF5/Zarr matrix into a clean float32 CSR matrix in row chunks."""
    n_rows, n_cols = int(X.shape[0]), int(X.shape[1])
    if n_rows == 0 or n_cols == 0:
        return sp.csr_matrix((n_rows, n_cols), dtype=np.float32)
    x_dt = getattr(X, "dtype", None)
    use_h5_cast = (
        getattr(type(X), "__module__", "").startswith("h5py")
        and hasattr(X, "astype")
        and isinstance(x_dt, np.dtype)
        and x_dt.kind in ("i", "u", "f")
        and x_dt != np.float32
    )
    src = X.astype(np.float32) if use_h5_cast else X
    chunks = [_to_clean_csr(src[s0 : min(n_rows, s0 + chunk_rows)], recover_linear=False) for s0 in range(0, n_rows, chunk_rows)]
    out = chunks[0] if len(chunks) == 1 else sp.vstack(chunks, format="csr")
    return _maybe_recover_or_warn_counts(out, warn=False)


def _extract_real_1d_obs(col: Any, n_obs: int) -> np.ndarray | None:
    """Extract a finite 1-D float64 vector from an obs column.

    Accepts numeric dtypes, real-convertible numeric strings, and numeric Categoricals;
    rejects bool, complex, temporal, and non-numeric values (returning None).
    """
    raw = col if hasattr(col, "dtype") else np.asarray(col)
    if raw.ndim != 1 or len(raw) != n_obs:
        return None
    dt = raw.dtype
    if isinstance(dt, np.dtype):
        k = dt.kind
        if k in ("i", "u", "f"):
            vals = np.asarray(raw, dtype=np.float64)
        elif k in ("b", "c", "M", "m"):
            return None
        elif k in ("U", "S"):
            try:
                vals = np.asarray(raw, dtype=np.float64)
            except (TypeError, ValueError, OverflowError):
                return None
        elif k == "O":
            raw_np = raw.to_numpy(copy=False) if hasattr(raw, "to_numpy") else raw
            if any(issubclass(t, _NON_REAL_OBS_TYPES) for t in set(map(type, raw_np))):
                return None
            try:
                vals = np.asarray(raw_np, dtype=np.float64)
            except (TypeError, ValueError, OverflowError):
                return None
        else:
            return None
        return vals if bool(np.all(np.isfinite(vals))) else None

    import pandas as pd

    if isinstance(dt, pd.CategoricalDtype):
        cats = _extract_real_1d_obs(dt.categories, len(dt.categories))
        if cats is None:
            return None
        codes = raw.cat.codes.to_numpy(copy=False) if hasattr(raw, "cat") else raw.codes
        return None if bool(np.any(codes < 0)) else cats[codes]
    kind = getattr(dt, "kind", None)
    if (
        kind in ("b", "c", "M", "m")
        or pd.api.types.is_bool_dtype(dt)
        or pd.api.types.is_complex_dtype(dt)
        or pd.api.types.is_datetime64_any_dtype(dt)
        or pd.api.types.is_timedelta64_dtype(dt)
    ):
        return None
    if kind in ("i", "u", "f") or pd.api.types.is_float_dtype(dt) or pd.api.types.is_integer_dtype(dt):
        vals = raw.to_numpy(dtype=np.float64, na_value=np.nan)
    elif isinstance(dt, pd.StringDtype):
        if hasattr(raw, "isna") and bool(raw.isna().any()):
            return None
        try:
            vals = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            return None
    else:
        return None
    return vals if bool(np.all(np.isfinite(vals))) else None


def _labels(obs: Any, key: str, name: str) -> np.ndarray:
    """The labels in a column of ``obs`` as text; every cell must have one."""
    if key not in obs.columns:
        raise KeyError(f"{name} '{key}' not found in adata.obs")
    missing = int(obs[key].isna().sum())
    if missing:
        raise ValueError(f"{name} '{key}': {missing} of {len(obs)} cells have no label (NaN or None); give them one, or leave them out.")
    return obs[key].astype(str).to_numpy()


def _normalize_batch_idx(batch_idx: Any, n_obs: int, return_map: bool = False):
    """Validate and canonically remap discrete labels to contiguous 0..K-1 int64 codes."""
    if batch_idx is None:
        codes = np.zeros(n_obs, dtype=np.int64)
        return (codes, None) if return_map else codes
    arr = np.asarray(batch_idx)
    if arr.ndim != 1 or arr.shape[0] != n_obs:
        raise ValueError(f"Label array must be 1-D of length {n_obs}, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.floating):
        raise ValueError("Labels must be integers or strings/categoricals, not floats.")
    if np.issubdtype(arr.dtype, np.integer):
        if arr.size > 0 and int(arr.min()) < 0:
            raise ValueError("Integer labels cannot be negative.")
        uniq, inv = np.unique(arr, return_inverse=True)
        lmap = {int(u): i for i, u in enumerate(uniq)}
        return (inv.astype(np.int64), lmap) if return_map else inv.astype(np.int64)
    if arr.dtype == object and any(v is None or type(v).__name__ == "NAType" or (isinstance(v, float) and v != v) for v in arr):
        raise ValueError("Some cells have no label (NaN or None); give them one, or leave them out.")
    uniq, inv = np.unique(arr.astype(str), return_inverse=True)
    lmap = {str(u): i for i, u in enumerate(uniq)}
    return (inv.astype(np.int64), lmap) if return_map else inv.astype(np.int64)


def _extract_aligned_empty_profile(
    adata: Any,
    empty_adata: Any,
    cell_totals: np.ndarray | None = None,
    return_sd_frac: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Extract empty-droplet gene sums (and empirical burst-lysis excess SD fraction) aligned to adata.var_names.

    Derives the empty-droplet UMI ceiling adaptively from the filtered cells' 5th-percentile
    depth (u_max = clamp(0.1 * Q_0.05(cell_UMI), 50, 500), defaulting to 100 when cell totals
    are not provided). When ``return_sd_frac=True``, also computes the exact zero-constant
    method-of-moments excess ambient fraction SD across empty droplets:
    ``sd_frac[g] = sqrt(max(0, sum_i ((x_ig - L_i p_g)^2 - x_ig)) / sum_i L_i^2)``.
    """
    ref_genes = np.asarray(adata.var_names, dtype=str)
    emp_genes = np.asarray(empty_adata.var_names, dtype=str)
    if len(np.unique(emp_genes)) != len(emp_genes):
        raise ValueError("empty_adata.var_names contains duplicate gene names; call var_names_make_unique() first.")
    emp_index = {g: i for i, g in enumerate(emp_genes)}
    missing = [g for g in ref_genes if g not in emp_index]
    if missing:
        raise ValueError(
            f"empty_adata is missing {len(missing)} genes present in adata.var_names (e.g. {missing[:5]})."
        )
    col_order = np.array([emp_index[g] for g in ref_genes], dtype=np.int64)

    u_max = 100.0
    if cell_totals is not None and cell_totals.size > 0:
        pos_c = cell_totals[cell_totals > 0]
        if pos_c.size > 0:
            q05 = float(np.quantile(pos_c, 0.05))
            u_max = float(np.clip(0.1 * q05, 50.0, 500.0))

    X_in = empty_adata.X
    if sp.issparse(X_in):
        if not isinstance(X_in, (sp.csr_matrix, sp.csc_matrix)):
            X_in = X_in.tocsr()
        validate_sparse_data(np.asarray(X_in.data))
        rt = np.asarray(X_in.sum(axis=1)).ravel()
        em = (rt > 0) & (rt <= u_max)
        if not np.any(em):
            warnings.warn(
                f"empty_adata has no barcodes with 0 < UMI <= {u_max:.1f}; falling back to all barcodes for ambient profile.",
                UserWarning,
                stacklevel=3,
            )
            X_emp = _to_clean_csr(X_in)
        else:
            X_emp = _to_clean_csr(X_in[em])
        raw_sum = np.asarray(X_emp.sum(axis=0)).ravel().astype(np.float64)
        L_emp = np.asarray(X_emp.sum(axis=1)).ravel().astype(np.float64)
        s_x2 = np.asarray(X_emp.power(2).sum(axis=0)).ravel().astype(np.float64)
        s_xL = np.asarray(X_emp.T.dot(L_emp)).ravel().astype(np.float64)
        s_L2 = float(np.sum(L_emp * L_emp))
    elif _is_backed_matrix(X_in):
        n_emp = int(X_in.shape[0])
        g_emp = int(X_in.shape[1])
        raw_sum = np.zeros(g_emp, dtype=np.float64)
        s_x2 = np.zeros(g_emp, dtype=np.float64)
        s_xL = np.zeros(g_emp, dtype=np.float64)
        s_L2 = 0.0
        fb_sum = np.zeros(g_emp, dtype=np.float64)
        fb_x2 = np.zeros(g_emp, dtype=np.float64)
        fb_xL = np.zeros(g_emp, dtype=np.float64)
        fb_L2 = 0.0
        any_em = False
        for s0 in range(0, n_emp, 32_768):
            e0 = min(n_emp, s0 + 32_768)
            sub = _to_clean_csr(X_in if (s0 == 0 and e0 == n_emp and sp.issparse(X_in)) else X_in[s0:e0])
            rt = np.asarray(sub.sum(axis=1)).ravel().astype(np.float64)
            fb_sum += np.asarray(sub.sum(axis=0)).ravel().astype(np.float64)
            fb_x2 += np.asarray(sub.power(2).sum(axis=0)).ravel().astype(np.float64)
            fb_xL += np.asarray(sub.T.dot(rt)).ravel().astype(np.float64)
            fb_L2 += float(np.sum(rt * rt))
            em = (rt > 0) & (rt <= u_max)
            if np.any(em):
                any_em = True
                sub_e = sub[em]
                rt_e = rt[em]
                raw_sum += np.asarray(sub_e.sum(axis=0)).ravel().astype(np.float64)
                s_x2 += np.asarray(sub_e.power(2).sum(axis=0)).ravel().astype(np.float64)
                s_xL += np.asarray(sub_e.T.dot(rt_e)).ravel().astype(np.float64)
                s_L2 += float(np.sum(rt_e * rt_e))
        if not any_em:
            warnings.warn(
                f"empty_adata has no barcodes with 0 < UMI <= {u_max:.1f}; falling back to all barcodes for ambient profile.",
                UserWarning,
                stacklevel=3,
            )
            raw_sum, s_x2, s_xL, s_L2 = fb_sum, fb_x2, fb_xL, fb_L2
    else:
        arr = np.asarray(X_in, dtype=np.float64)
        validate_sparse_data(arr)
        rt = arr.sum(axis=1)
        em = (rt > 0) & (rt <= u_max)
        if not np.any(em):
            warnings.warn(
                f"empty_adata has no barcodes with 0 < UMI <= {u_max:.1f}; falling back to all barcodes for ambient profile.",
                UserWarning,
                stacklevel=3,
            )
            arr_e = arr
        else:
            arr_e = arr[em]
        rt_e = arr_e.sum(axis=1)
        raw_sum = arr_e.sum(axis=0)
        s_x2 = (arr_e * arr_e).sum(axis=0)
        s_xL = arr_e.T @ rt_e
        s_L2 = float(np.sum(rt_e * rt_e))

    if float(raw_sum.sum()) <= 0.0:
        raise ValueError("empty_adata has zero total counts after empty-droplet selection.")
    p_e = raw_sum / max(float(raw_sum.sum()), 1.0)
    excess_e = np.maximum(s_x2 - 2.0 * p_e * s_xL + (p_e * p_e) * s_L2 - raw_sum, 0.0)
    sd_frac_emp = np.sqrt(excess_e / max(s_L2, 1.0))
    if return_sd_frac:
        return raw_sum[col_order], sd_frac_emp[col_order]
    return raw_sum[col_order]



def _stable_gene_ids(adata: Any) -> np.ndarray | None:
    """Accession of every gene (``var['gene_id']``, or ``var['gene_ids']`` as scanpy names it), if there is a different one for each."""
    for column in ("gene_id", "gene_ids"):
        if column in adata.var.columns:
            ids = np.asarray(adata.var[column].astype(str), dtype=str)
            return ids if len(np.unique(ids)) == len(ids) else None
    return None


def _empty_gene_order(adata: Any | None, empty: Any, n_genes: int) -> np.ndarray:
    """Columns of ``empty`` that hold the genes of the cells, in their order.

    By gene ID where both have one, else by name; without names on both sides, by position. Names that occur more than once are
    told apart by the order in which they occur, as ``var_names_make_unique`` does.
    """
    if adata is None or not _is_anndata(empty):
        n_empty = int(empty.shape[1])
        if n_empty != n_genes:
            raise ValueError(f"empty_adata has {n_empty} genes and the counts have {n_genes}: without gene names on both sides they must be the same genes in the same order.")
        warnings.warn("empty_adata with non-AnnData input: genes are matched by column position.", UserWarning, stacklevel=5)
        return np.arange(n_genes, dtype=np.int64)
    ref, emp = _stable_gene_ids(adata), _stable_gene_ids(empty)
    if ref is None or emp is None or not np.isin(ref, emp).all():
        ref, emp = (np.asarray(x.var_names, dtype=str) for x in (adata, empty))
        if len(np.unique(emp)) != len(emp):
            if np.array_equal(ref, emp):
                return np.arange(n_genes, dtype=np.int64)
            warnings.warn("empty_adata.var_names contains duplicate gene names and there are no unique gene IDs to match: repeated names are matched in the order in which they occur.", UserWarning, stacklevel=5)
            ref, emp = (np.asarray(_dedup_names(x.tolist()), dtype=str) for x in (ref, emp))
    index = {g: i for i, g in enumerate(emp.tolist())}
    missing = [g for g in ref.tolist() if g not in index]
    if missing:
        raise ValueError(
            f"empty_adata is missing {len(missing)} genes present in adata.var_names (e.g. {missing[:5]})."
        )
    return np.array([index[g] for g in ref.tolist()], dtype=np.int64)


def _deepest_empty(cell_totals: np.ndarray) -> float:
    """Barcodes as deep as the cells (their 5th percentile) are not taken for empty: a cell may be in them."""
    positive = cell_totals[cell_totals > 0]
    return float(np.quantile(positive, 0.05)) if positive.size else math.inf


def _summarise_lanes(
    empty: Any, col_order: np.ndarray, lanes: list[tuple[np.ndarray | None, np.ndarray]], device: torch.device
) -> list[np.ndarray | None]:
    """[3, genes] summary of the empty droplets of every lane (see ``summarise_empties``), genes in ``col_order``.

    ``lanes``: which barcodes of ``empty`` belong to the lane (None: all of them), and the depths of the lane's cells. A lane
    without any counts gets None.
    """
    X_in = empty.X if _is_anndata(empty) else empty
    n_all, n_genes = int(X_in.shape[0]), int(X_in.shape[1])
    is_bk_em = _is_backed_matrix(X_in)
    step = 32_768 if is_bk_em else max(n_all, 1)
    read = lambda a: _to_clean_csr(X_in[a:min(a + step, n_all)] if is_bk_em else X_in)
    starts = range(0, n_all, max(step, 1))
    held = read(0) if step >= n_all else None                                 # in memory: cleaned once
    part = lambda a: held if held is not None else read(a)
    totals = np.concatenate([np.asarray(part(a).sum(axis=1)).ravel() for a in starts]) if n_all else np.zeros(0)
    found: list[np.ndarray | None] = []
    for mine, cell_totals in lanes:
        u_max = _deepest_empty(cell_totals)
        some = (totals > 0) if mine is None else (totals > 0) & mine
        use = some & (totals <= u_max)
        if not np.any(some):
            found.append(None)
            continue
        if not np.any(use):
            warnings.warn(
                f"empty_adata has no barcodes with 0 < UMI <= {u_max:.1f}; falling back to all barcodes for ambient profile.",
                UserWarning,
                stacklevel=5,
            )
            use = some

        def blocks():
            for a in starts:
                sub = part(a)[use[a:a + step]].tocoo()
                for i in range(0, sub.nnz, 8_000_000):
                    q = slice(i, i + 8_000_000)
                    yield tuple(torch.as_tensor(x[q], device=device) for x in (sub.row.astype(np.int64) + a, sub.col.astype(np.int64), sub.data))          # every barcode has a number of its own

        found.append(summarise_empties(blocks, n_genes, device)[:, col_order])
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return found


def _summarise_empty_droplets(adata: Any | None, empty: Any, cell_totals: np.ndarray, device: torch.device, n_genes: int | None = None) -> np.ndarray:
    """[3, genes] summary of all empty droplets together, genes in the order of ``adata.var_names`` (or of the counts, if they have no names)."""
    order = _empty_gene_order(adata, empty, int(adata.n_vars) if n_genes is None else n_genes)
    summary = _summarise_lanes(empty, order, [(None, cell_totals)], device)[0]
    if summary is None:
        raise ValueError("empty_adata has zero total counts after empty-droplet selection.")
    return summary


def _resolve_empties(
    adata: Any | None, empty: Any, n_genes: int, cell_totals: np.ndarray, sample_idx: np.ndarray, sample_map: dict | None,
    sample_key: str | None, device: torch.device,
) -> list[np.ndarray | None]:
    """Summary of the empty droplets of every sample, each from its own lane; None for a sample of which there are none.

    ``empty``: one set of droplets, split by ``obs[sample_key]`` if it has that column and shared by all samples if not, or a
    mapping from sample to its droplets (objects or paths).
    """
    n_samples = int(sample_idx.max()) + 1
    names = [str(k) for k, _ in sorted(sample_map.items(), key=lambda kv: kv[1])] if sample_map is not None else [None] * n_samples
    depths = [cell_totals[sample_idx == s] for s in range(n_samples)]
    if isinstance(empty, Mapping):
        given = {str(k): v for k, v in empty.items()}
        if names == [None] and len(given) == 1:
            names = list(given)
        labels, found = list(given), []
        for name, depth in zip(names, depths):
            if name not in given:
                found.append(None)
                continue
            lane, _ = _coerce_input(given[name])
            found += _summarise_lanes(lane, _empty_gene_order(adata, lane, n_genes), [(None, depth)], device)
    else:
        if sample_key is None or not _is_anndata(empty) or sample_key not in empty.obs.columns:
            shared = _summarise_empty_droplets(adata, empty, cell_totals, device, n_genes)
            if n_samples > 1:
                warnings.warn(
                    f"empty_adata does not say which sample its droplets are from{f' (no obs[{sample_key!r}])' if sample_key else ''}: "
                    f"one soup profile is shared by all {n_samples} samples. Tag them, or pass a dict of sample to empty droplets.",
                    UserWarning,
                    stacklevel=4,
                )
            return [shared] * n_samples
        lane_of = empty.obs[sample_key].astype(str).to_numpy()
        labels = np.unique(lane_of).tolist()
        found = _summarise_lanes(empty, _empty_gene_order(adata, empty, n_genes), [(lane_of == name, depth) for name, depth in zip(names, depths)], device)
    lacking = [name for name, summary in zip(names, found) if summary is None]
    if lacking:
        warnings.warn(
            f"empty_adata has no droplets of {len(lacking)} of {n_samples} samples (e.g. {lacking[:3]}; it has {labels[:3]}): "
            "their soup is estimated from their own droplets.",
            UserWarning,
            stacklevel=4,
        )
    return found


def _own_empties(mat: RowBlockMatrix, sample_starts: np.ndarray, occupied: np.ndarray, totals: np.ndarray, device: torch.device) -> list[np.ndarray | None]:
    """The same summary for every sample from the droplets of an unfiltered matrix that hold no cell; None where there are fewer than ``ENOUGH``."""
    found: list[np.ndarray | None] = []
    for a, b in zip(sample_starts[:-1].tolist(), sample_starts[1:].tolist()):
        cells, depth = occupied[a:b], totals[a:b]
        use = ~cells & (depth > 0) & (depth <= _deepest_empty(depth[cells]))
        if int(use.sum()) < ENOUGH or not cells.any():
            found.append(None)
            continue
        use_t = torch.as_tensor(use, device=device)

        def blocks():
            for r0, _, row, gene, x in mat.iter_row_range(a, b):
                for i in range(0, row.numel(), 8_000_000):
                    q = slice(i, i + 8_000_000)
                    keep = use_t[row[q].long() + (r0 - a)]
                    yield row[q][keep].long() + (r0 - a), gene[q][keep].long(), x[q][keep]

        found.append(summarise_empties(blocks, mat.n_vars, device))
    return found


def _as_stack(empties: np.ndarray | list[np.ndarray | None] | None) -> np.ndarray | list[np.ndarray | None] | None:
    """[samples, 3, genes] if every sample has a summary, None if no sample has one, else the list."""
    if not isinstance(empties, list):
        return empties
    lacking = [e is None for e in empties]
    return None if all(lacking) else empties if any(lacking) else np.stack(empties)


def _put_back_empty_rows(amb: dict, occupied: np.ndarray, occupancy: np.ndarray, totals: np.ndarray, X_src: Any, row_order: np.ndarray | None, device: torch.device) -> dict:
    """Results of the ambient model, which saw droplets with a cell only, for all droplets.

    Nothing is removed from a droplet without a cell: its counts stay as they are, for it is marked as empty. The share of
    ambient RNA that is estimated for it is the probability that it holds no cell.
    """
    rows = torch.as_tensor(occupied, device=device)
    out = dict(amb)
    for name, rest in (("ambient_fraction", np.zeros(len(occupied))), ("estimated_ambient_fraction", (1.0 - occupancy) * (totals > 0))):
        out[name] = torch.as_tensor(rest, dtype=torch.float32, device=device)
        out[name][rows] = amb[name]
    if amb["X_clean"] is not None:
        order = np.arange(len(occupied), dtype=np.int64) if row_order is None else row_order
        raw = RowBlockMatrix(X_src, device=torch.device("cpu"), row_order=order[~occupied])
        stack = sp.vstack([amb["X_clean"], *(raw._extract_row_slice_csr(a, b) for a, b in raw._blocks)], format="csr")
        place = np.empty(len(occupied), dtype=np.int64)
        place[np.concatenate([np.flatnonzero(occupied), np.flatnonzero(~occupied)])] = np.arange(len(occupied))
        out["X_clean"] = stack[place]
    return out


def _round_counts(X: sp.csr_matrix, seed: int) -> sp.csr_matrix:
    """Whole counts that are right on average: every count is rounded up with the probability of its fraction, else down."""
    x = X.data.astype(np.float64)
    whole = np.floor(x)
    whole += np.random.default_rng(seed).random(x.shape) < x - whole
    kind = np.int32 if x.size == 0 or whole.max() <= np.iinfo(np.int32).max else np.int64
    out = sp.csr_matrix((whole.astype(kind), X.indices.copy(), X.indptr.copy()), shape=X.shape)
    out.eliminate_zeros()
    return out


class BackedResult(dict):
    """Result of fitting an AnnData whose counts stay on disk.

    It can be used as the AnnData that an in-memory fit returns (``result.obs``, ``result.obsm``, ``result.write_h5ad(...)``;
    ``result.adata`` is that object, and its ``X`` still reads from the input file), and as the dict of arrays that a matrix
    input returns (``result["Z"]``). The object that was passed in is left as it was.
    """

    def __init__(self, adata: Any, arrays: dict):
        super().__init__(arrays)
        self.adata = adata

    def __getattr__(self, name: str) -> Any:
        if name == "adata" or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.adata, name)

    def __getitem__(self, key: Any) -> Any:
        return super().__getitem__(key) if isinstance(key, str) else self.adata[key]


def _on_disk_view(adata: Any) -> Any:
    """An AnnData of its own with the annotation of a backed one, and with the counts where they are."""
    return type(adata)(
        X=adata.X, obs=adata.obs.copy(), var=adata.var.copy(), uns=dict(adata.uns), obsm=dict(adata.obsm), varm=dict(adata.varm),
        obsp=dict(adata.obsp), varp=dict(adata.varp), layers={k: adata.layers[k] for k in adata.layers if k is not None},  # None: X itself, to anndata 0.13
        raw=None if adata.raw is None else {"X": adata.raw.X, "var": adata.raw.var, "varm": dict(adata.raw.varm)},
    )


class Meniscus:
    """Unified count-physics preprocessing for single-cell RNA-seq with zero tuning knobs.

    Jointly estimates from raw sparse count matrices (in-memory or backed AnnData):
      - Per-sample physical PCR amplification unification (phi_s >= 1.0),
      - Ambient RNA decontamination (cleaned sparse counts and true removed fraction),
      - Doublet posterior probabilities and capture-channel doublet prevalence,
      - Conditional Empirical-Bayes gene dispersion and leave-one-out streaming denoising,
      - Batch-aware latent representation with zero-drift online ``transform()`` and ``save()``/``load()``.
    """

    def __init__(self, device: str | torch.device = "auto", seed: int = 0, n_threads: int | None = None):
        """``n_threads``: CPU threads to use (None: as many as torch is set to). Samples are worked on side by side within them.

        The number is no setting of the model, but the decomposition of all cells rounds differently between numbers, and the
        simulated doublets amplify that: on larger data, doublet scores are reproducible for one number, not between numbers.
        """
        self.device = resolve_device(device)
        self.seed = int(seed)
        self.n_threads = None if n_threads is None else max(1, int(n_threads))
        self.fitted_ = False
        self.align_state_ = None
        self.batch_key_ = None
        self.sample_key_: str | None = None
        self.has_latent_structure_: bool = False
        self.ambient_fraction_: np.ndarray | None = None
        self.estimated_ambient_fraction_: np.ndarray | None = None
        self._fit_csr_fp_: str | None = None
        self._fit_clean_fp_: str | None = None

    def fit(
        self,
        data: Any,
        batch_key: str | None = None,
        sample_key: str | None = None,
        batch_idx: Any | None = None,
        sample_idx: Any | None = None,
        layer: str | None = None,
        empty_profile: np.ndarray | None = None,
        empty_adata: Any | None = None,
        materialize_clean: bool = False,
    ) -> "Meniscus":
        """Fit Meniscus on an AnnData, sparse/dense matrix, ``.pbx`` path/URL, or ``.h5ad`` path and return ``self``.

        As ``fit_transform`` does, it writes its results into the AnnData that it is given; pass ``adata.copy()`` to keep that as it is."""
        self.fit_transform(
            data, batch_key=batch_key, sample_key=sample_key, batch_idx=batch_idx, sample_idx=sample_idx,
            layer=layer, empty_profile=empty_profile, empty_adata=empty_adata, copy=False, materialize_clean=materialize_clean,
        )
        return self

    def fit_transform(
        self,
        data: Any,
        batch_key: str | None = None,
        sample_key: str | None = None,
        batch_idx: Any | None = None,
        sample_idx: Any | None = None,
        layer: str | None = None,
        empty_profile: np.ndarray | None = None,
        empty_adata: Any | None = None,
        copy: bool = False,
        materialize_clean: bool = True,
        round_counts: bool = False,
    ) -> Any:
        """Fit Meniscus on raw UMI/read counts and return the processed object.

        Parameters
        ----------
        batch_key / batch_idx:
            Integration batch covariate (controls cross-batch alignment and within-batch gene variance).
        sample_key / sample_idx:
            Optional physical microfluidic capture channel (controls PCR factor phi_s, doublet
            simulation, and ambient decontamination). Defaults to batch_key / batch_idx when omitted,
            preserving 100% backward compatibility while handling multiplexed/hashed cohorts cleanly.
        empty_adata:
            Empty droplets that tell what is in the soup: AnnData, matrix or path. With several samples, each takes its own: tag
            the droplets in ``obs[sample_key]``, or pass a dict of sample to droplets. An unfiltered matrix needs none: its empty
            droplets are found, used, and marked in ``obs['meniscus_is_empty']``.
        materialize_clean:
            If False on very large out-of-core runs, skips assembling full host CSR X_clean while
            still computing all latent, doublet, ambient_fraction, and dispersion outputs.
        round_counts:
            If True, cleaned counts are whole numbers (int32), for tools that ask for them. Each is rounded up or down at random
            (from ``seed``) so that it is right on average. They are molecules, also if the input was scaled per cell.
        """
        with thread_budget(self.n_threads), _cuda_deterministic_scope(self.device):
            return self._fit_transform_impl(
                data,
                batch_key=batch_key,
                sample_key=sample_key,
                batch_idx=batch_idx,
                sample_idx=sample_idx,
                layer=layer,
                empty_profile=empty_profile,
                empty_adata=empty_adata,
                copy=copy,
                materialize_clean=materialize_clean,
                round_counts=round_counts,
            )

    def fit_embed(
        self,
        data: Any,
        batch: Any | None = None,
        sample_key: Any | None = None,
        layer: str | None = None,
        copy: bool = True,
        batch_key: Any | None = None,
    ) -> np.ndarray:
        """Fit the embedding alone, and return it: float32 [cells, ``K_star_``], with no column if the cells have no structure.

        It is the embedding of ``fit_transform`` without the doublet scores and the cleaned counts, which take most of the time.
        With one batch it is the same to the last bit; several are aligned without knowing which cells are likely doublets.
        ``transform``, ``save`` and ``to_arrays`` work as after ``fit_transform``.

        Parameters
        ----------
        data:
            Raw counts: AnnData (also ``backed``), sparse or dense matrix, or a path to ``.h5ad``, ``.pbx`` or Cell Ranger output.
        batch / sample_key:
            Batches to align, and capture channels (None: the batches): a column of ``obs``, or one label for each cell.
        copy:
            If False, an AnnData also gets ``obsm['X_meniscus']``, ``obs['meniscus_occupancy']`` and ``obs['meniscus_is_empty']``.
        batch_key:
            The same as ``batch``, by the name that it has in ``fit_transform``.
        """
        if batch_key is not None:
            if batch is not None:
                raise TypeError("fit_embed() takes batch or batch_key, not both.")
            batch = batch_key
        keys = {}
        for name, labels in (("batch", batch), ("sample", sample_key)):
            if isinstance(labels, str) and (sp.issparse(data) or isinstance(data, np.ndarray)):
                raise TypeError(f"{labels!r} names a column of obs, which a matrix has not: pass one label for each cell.")
            keys[f"{name}_key" if isinstance(labels, str) else f"{name}_idx"] = labels
        with thread_budget(self.n_threads), _cuda_deterministic_scope(self.device):
            Z, occupancy, is_empty = self._fit_transform_impl(data, layer=layer, materialize_clean=False, embed_only=True, **keys)
        if not copy and _is_anndata(data):
            data.obsm["X_meniscus"], data.obs["meniscus_occupancy"], data.obs["meniscus_is_empty"] = Z, occupancy, is_empty
        return Z

    def _fit_transform_impl(
        self,
        data: Any,
        batch_key: str | None = None,
        sample_key: str | None = None,
        batch_idx: Any | None = None,
        sample_idx: Any | None = None,
        layer: str | None = None,
        empty_profile: np.ndarray | None = None,
        empty_adata: Any | None = None,
        copy: bool = False,
        materialize_clean: bool = True,
        round_counts: bool = False,
        embed_only: bool = False,
    ) -> Any:
        packed = None
        if _is_h5ad_path(data):
            lanes = None if sample_idx is not None else sample_key if sample_key is not None else batch_key if batch_idx is None else None
            packed = _open_large_h5ad(os.fspath(data), layer, lanes)
        data, from_path = (packed[0], True) if packed is not None else _coerce_input(data, layer)
        if empty_adata is not None:
            empty_adata, _ = _coerce_input(empty_adata)
        is_ad = _is_anndata(data)
        is_backed = False
        on_disk = False
        if is_ad:
            is_backed = bool(getattr(data, "isbacked", False))
            if is_backed and copy:
                raise ValueError("copy=True is not supported for backed AnnData; use copy=False or materialize first.")
            adata, layer = (data, layer) if packed is not None else _take_raw(data, layer)
            if copy and not is_backed and not from_path and adata is data:     # what was just read, or taken from .raw, is nobody else's
                adata = data.copy()
            X_raw_in = adata.layers[layer] if packed is None and layer is not None else adata.X
            if packed is not None:
                X_src = packed[1]
                N_full, G_full = X_src.shape
            elif is_backed or _is_backed_matrix(X_raw_in):
                on_disk = True
                X_maybe, bk_rec = _backed_maybe_recover_linear(X_raw_in, warn=True)
                is_backed = not bk_rec
                X_src = X_maybe
                N_full, G_full = int(X_src.shape[0]), int(X_src.shape[1])
            else:
                X_src = _to_clean_csr(X_raw_in, check_non_int=True)
                N_full, G_full = X_src.shape

            if batch_idx is None and batch_key is not None:
                batch_idx_np, batch_lmap = _normalize_batch_idx(_labels(adata.obs, batch_key, "batch_key"), N_full, return_map=True)
            else:
                batch_idx_np, batch_lmap = _normalize_batch_idx(batch_idx, N_full, return_map=True)

            if sample_idx is None and sample_key is not None:
                sample_idx_np, sample_lmap = _normalize_batch_idx(_labels(adata.obs, sample_key, "sample_key"), N_full, return_map=True)
            elif sample_idx is not None:
                sample_idx_np, sample_lmap = _normalize_batch_idx(sample_idx, N_full, return_map=True)
            else:
                sample_idx_np, sample_lmap = batch_idx_np, batch_lmap
        else:
            adata = None
            if _is_backed_matrix(data):
                X_maybe, bk_rec = _backed_maybe_recover_linear(data, warn=True)
                is_backed = not bk_rec
                X_src = X_maybe
                N_full, G_full = int(X_src.shape[0]), int(X_src.shape[1])
            else:
                X_src = _to_clean_csr(data, check_non_int=True)
                N_full, G_full = X_src.shape
            batch_idx_np, batch_lmap = _normalize_batch_idx(batch_idx, N_full, return_map=True)
            if sample_idx is not None:
                sample_idx_np, sample_lmap = _normalize_batch_idx(sample_idx, N_full, return_map=True)
            else:
                sample_idx_np, sample_lmap = batch_idx_np, batch_lmap

        if N_full == 0 or G_full == 0:
            raise ValueError(f"Input count matrix must be non-empty, got shape {(N_full, G_full)}")

        # Compute gene sums and cell totals in O(nnz) (streamed for backed datasets)
        if packed is not None:
            gene_sum, totals, row_colw, col_w = np.zeros(G_full), np.zeros(N_full), np.zeros(N_full), _row_fp_col_weights(G_full)
            for a, b in X_src.tiles():
                sub = X_src.rows(slice(a, b)).astype(np.float64)
                gene_sum += np.asarray(sub.sum(axis=0)).ravel()
                totals[a:b], row_colw[a:b] = np.asarray(sub.sum(axis=1)).ravel(), sub @ col_w
            cell_totals = totals
            if packed[2] is not None:                                          # back to the order of the file
                back = np.argsort(packed[2])
                cell_totals, row_colw = totals[back], row_colw[back]
        elif not is_backed:
            gene_sum = np.asarray(X_src.sum(axis=0)).ravel()
            cell_totals = np.asarray(X_src.sum(axis=1)).ravel()
        else:
            gene_sum = np.zeros(G_full, dtype=np.float64)
            cell_totals = np.zeros(N_full, dtype=np.float64)
            bk_row_colw = np.zeros(N_full, dtype=np.float64)
            bk_col_w = _row_fp_col_weights(G_full)
            bk_nz = 0
            bk_nni = 0
            bk_max = 0.0
            bk_all1 = True
            for s0 in range(0, N_full, 32_768):
                e0 = min(N_full, s0 + 32_768)
                sub = _to_clean_csr(X_src if (s0 == 0 and e0 == N_full and sp.issparse(X_src)) else X_src[s0:e0], check_non_int=False, recover_linear=False)
                nz_bk = sub.data[sub.data > 0.0]
                if nz_bk.size > 0:
                    bk_nz += int(nz_bk.size)
                    bk_nni += int(np.count_nonzero(np.abs(nz_bk - np.rint(nz_bk)) > 1e-4))
                    cm_bk = float(nz_bk.max())
                    if cm_bk > bk_max:
                        bk_max = cm_bk
                    bk_all1 = bk_all1 and (cm_bk == 1.0 and float(nz_bk.min()) == 1.0)
                gene_sum += np.asarray(sub.sum(axis=0)).ravel().astype(np.float64)
                cell_totals[s0:e0] = np.asarray(sub.sum(axis=1)).ravel().astype(np.float64)
                bk_row_colw[s0:e0] = np.asarray(sub.dot(bk_col_w), dtype=np.float64).ravel()
            if bk_nz > 0:
                if bk_nni > 0:
                    warnings.warn(
                        f"Input matrix contains fractional entries ({100.0 * bk_nni / bk_nz:.2f}% non-integer; "
                        f"max={bk_max:.4g}). Meniscus count physics expects raw non-negative molecule counts.",
                        UserWarning,
                        stacklevel=2,
                    )
                elif bk_all1:
                    warnings.warn(
                        "Input matrix is strictly binary (all nonzero entries equal 1). "
                        "Meniscus count physics expects raw non-negative molecule counts.",
                        UserWarning,
                        stacklevel=2,
                    )

        active_genes = gene_sum > 0
        if not np.any(active_genes):
            raise ValueError("Input count matrix contains only zeros.")
        active_idx = np.flatnonzero(active_genes).astype(np.int64)
        G_act = int(active_idx.size)
        if N_full * G_act < 250_000:                                           # threads would gain little, and on a busy computer take many times longer, waiting for each other
            torch.set_num_threads(1)                                           # ``thread_budget`` restores them
        B = int(batch_idx_np.max()) + 1
        S = int(sample_idx_np.max()) + 1
        empties: np.ndarray | list[np.ndarray | None] | None = None
        if empty_profile is not None:
            ep_arr = np.asarray(empty_profile, dtype=np.float64)
            if not np.all(np.isfinite(ep_arr)) or float(ep_arr.min()) < 0.0:
                raise ValueError("empty_profile must contain finite non-negative values.")
            if ep_arr.ndim == 1 and ep_arr.shape[0] != G_full:
                raise ValueError(f"empty_profile length ({ep_arr.shape[0]}) != n_vars ({G_full})")
            if ep_arr.ndim == 2 and ep_arr.shape != (S, G_full):
                raise ValueError(f"2-D empty_profile must have shape ({S}, {G_full}), got {ep_arr.shape}")
            if ep_arr.ndim not in (1, 2):
                raise ValueError(f"empty_profile must be 1-D or 2-D, got {ep_arr.ndim}-D")
            total = ep_arr.sum(axis=-1, keepdims=True)
            if float(total.min()) <= 0.0:
                raise ValueError("empty_profile must have a positive total.")
            empties = empties_from_profile(ep_arr / total, S)[..., active_genes]
        elif empty_adata is not None:
            eff_key = None if sample_idx is not None else (sample_key if sample_key is not None else (batch_key if batch_idx is None else None))
            summaries = _resolve_empties(adata, empty_adata, G_full, cell_totals, sample_idx_np, sample_lmap, eff_key, self.device)
            empties = [None if e is None or not e[0, active_genes].any() else e[:, active_genes] for e in summaries]
            empties = None if all(e is None for e in empties) else empties

        device = self.device
        # Stable permutation grouping cells contiguously by physical sample_idx ONCE -> strictly O(nnz)!
        if S > 1:
            s_order, s_inv_order, sample_starts = build_group_order(sample_idx_np, S)
            b_idx_ord_np = batch_idx_np[s_order]
            s_idx_ord_np = sample_idx_np[s_order]
            row_order = s_order
        else:
            s_order = None
            s_inv_order = None
            sample_starts = np.array([0, N_full], dtype=np.int64)
            b_idx_ord_np = batch_idx_np
            s_idx_ord_np = sample_idx_np
            row_order = None

        src_order = None if packed is not None and packed[2] is not None else row_order          # packed counts are in the order of the samples already
        mat_src = RowBlockMatrix(X_src, device=device, active_genes=active_genes, row_order=src_order)
        # Molecules behind log-normalized values, if they are certain, say what is a cell, a type and a doublet; cleaned are the values themselves
        X_mol = getattr(X_src, "_meniscus_log1p_mol_csr", X_src)
        mat = mat_src if X_mol is X_src else RowBlockMatrix(X_mol, device=device, active_genes=active_genes, row_order=src_order)
        b_idx = torch.as_tensor(b_idx_ord_np, dtype=torch.long, device=device)
        s_idx = torch.as_tensor(s_idx_ord_np, dtype=torch.long, device=device)

        # 1. Unsupervised per-sample droplet occupancy (zero-cutoff symmetric molecular + asymmetric log-depth)
        occ_w_np, occ_ev = estimate_sample_occupancy_blocks(mat, sample_starts, S, G_act)
        occ_active = (occ_ev > 0.0) and (float(occ_w_np.min()) < 0.9999)
        occ_t = torch.as_tensor(np.maximum(occ_w_np, 1e-300), dtype=torch.float64, device=device) if occ_active else None
        occ_keep_np = (occ_w_np >= 0.5) if occ_active else None
        if occ_keep_np is not None and 50 <= int(occ_keep_np.sum()) < N_full:
            occ_keep_t = torch.as_tensor(occ_keep_np, dtype=torch.bool, device=device)
            occ_row_order = (src_order[occ_keep_np] if src_order is not None else np.flatnonzero(occ_keep_np).astype(np.int64))
            mat_occ = RowBlockMatrix(X_mol, device=device, active_genes=active_genes, row_order=occ_row_order)
            b_occ = b_idx[occ_keep_t] if b_idx is not None else None
            occ_counts_s = np.array([int(occ_keep_np[sample_starts[si] : sample_starts[si + 1]].sum()) for si in range(S)], dtype=np.int64)
            occ_starts = np.concatenate([[0], np.cumsum(occ_counts_s)])
            mat_stat, stat_starts, stat_n = mat_occ, occ_starts, int(mat_occ.n_obs)
        else:
            occ_keep_t = None
            mat_occ = None
            b_occ = None
            occ_starts = None
            mat_stat, stat_starts, stat_n = mat, sample_starts, N_full

        # 1b. Pass-1 per-sample physical PCR amplification factor phi_s_init >= 1.0 (low-mean Fano on occupied rows)
        phi_s = estimate_batch_pcr_factor(mat_stat, stat_starts, S, G_act)
        phi_cell = phi_s[s_idx]

        def _run_spectral(phi_c, th_in, *, compute_null, K_fixed):
            if np.count_nonzero(cell_totals > 0) < 2 or G_act < 2:             # one cell alone has no structure
                L_triv = torch.zeros(N_full, dtype=torch.float32, device=device)
                for _r0, _r1, _rl, _cl, _vl in mat.iter_blocks():
                    if _rl.numel() > 0:
                        L_triv[_r0:_r1].scatter_add_(0, _rl.long(), _vl / phi_c[_r0:_r1][_rl.long()])
                return {
                    "Z": torch.empty((N_full, 0), dtype=torch.float32, device=device),
                    "U": torch.empty((N_full, 0), dtype=torch.float32, device=device),
                    "S": torch.empty(0, dtype=torch.float32, device=device),
                    "V": torch.empty((G_act, 0), dtype=torch.float32, device=device),
                    "cm_w": torch.zeros(G_act, dtype=torch.float32, device=device),
                    "w_g": torch.zeros(G_act, dtype=torch.float32, device=device),
                    "p_glob": torch.full((G_act,), 1.0 / max(G_act, 1), dtype=torch.float32, device=device),
                    "th_med": 10.0,
                    "L": L_triv.clamp(min=1.0),
                    "L_ref": float(L_triv.clamp(min=1.0).median().item()) if N_full > 0 else 1.0,
                    "K_star": 0,
                    "K_raw": 0,
                    "tau_null": 0.0,
                    "gene_weight": torch.zeros(G_act, dtype=torch.float32, device=device),
                    "gene_significance": torch.zeros(G_act, dtype=torch.float32, device=device),
                    "gene_amplitude": torch.zeros(G_act, dtype=torch.float32, device=device),
                    "gene_within_batch_share": torch.zeros(G_act, dtype=torch.float32, device=device),
                    "n_selected_genes": 0,
                    "emb_mode": "asinh_pearson",
                }
            if mat_occ is not None:
                st_sub = anscombe_nb_svd(
                    mat_occ, phi_c[occ_keep_t], b_occ, B, th_in,
                    compute_null=compute_null, K_fixed=K_fixed, seed=self.seed,
                )
                Z_all, L_all = project_anscombe_nb_frozen(mat, st_sub, phi_cell=phi_c)
                st_all = dict(st_sub)
                st_all["Z"] = Z_all
                st_all["L"] = L_all
                if int(st_all["K_star"]) == 0:
                    st_all["U"] = torch.empty((N_full, 0), dtype=torch.float32, device=device)
                return st_all
            return anscombe_nb_svd(
                mat, phi_c, b_idx, B, th_in,
                compute_null=compute_null, K_fixed=K_fixed, seed=self.seed,
            )

        # 2. Pass 1: Fast streamed Anscombe-NB SVD -> aligned micro-states -> unconditional conditional phi_s & theta_g
        th_init = torch.full((G_act,), 10.0, dtype=torch.float32, device=device)
        p1 = _run_spectral(phi_cell, th_init, compute_null=False, K_fixed=30)
        M_micro = max(2, int(round(math.sqrt(stat_n) * 0.5)))
        Z_p1_stat = p1["Z"][occ_keep_t] if occ_keep_t is not None else p1["Z"]
        b_p1_stat = b_occ if occ_keep_t is not None else b_idx
        Z_for_theta = (
            batch_unique_safe_align(Z_p1_stat, b_p1_stat, torch.ones(stat_n, device=device), B, n_rounds=3, seed=self.seed)
            if B > 1
            else Z_p1_stat
        )
        state_idx = fast_kmeans_anchors(Z_for_theta, M_micro, seed=self.seed)
        M = int(state_idx.max().item()) + 1

        # Unconditional within-cluster occupied-strata PCR factor refinement (eliminates DE inflation on UMI!)
        phi_s = refine_conditional_sample_pcr_factor(mat_stat, state_idx, stat_starts, M, S, G_act)
        phi_cell = phi_s[s_idx]
        phi_stat = phi_cell[occ_keep_t] if occ_keep_t is not None else phi_cell

        # Estimate conditional EB NB dispersion theta_g on effective molecule counts in O(nnz)
        theta_g = estimate_conditional_eb_dispersion_streamed(
            mat_stat, phi_stat, state_idx, stat_starts, M, S, G_act
        )
        del p1, Z_for_theta

        # 3. Pass 2: Globally centered self-stopping block Anscombe-NB SVD with 3-draw exact NB parallel null
        spec_raw = _run_spectral(phi_cell, theta_g, compute_null=True, K_fixed=None)
        L_eff = spec_raw["L"]
        K_star = spec_raw["K_star"]
        K_raw = spec_raw["K_raw"]

        def no_doublets() -> dict:
            return {
                "doublet_prob": torch.zeros(N_full, dtype=torch.float32, device=device),
                "log_bf": torch.zeros(N_full, dtype=torch.float32, device=device),
                "pi_d_batch": torch.zeros(S, dtype=torch.float32, device=device),
            }

        def no_soup(X_clean: sp.csr_matrix | None) -> dict:
            return {
                "X_clean": X_clean,
                "ambient_fraction": torch.zeros(N_full, dtype=torch.float32, device=device),
                "estimated_ambient_fraction": torch.zeros(N_full, dtype=torch.float32, device=device),
                "p_amb": torch.zeros((S, G_act), dtype=torch.float32, device=device),
                "M_lin": 1,
            }

        has_latent_structure = bool(K_star > 0)
        if not has_latent_structure:
            # Rank test detected no latent biological structure (K_raw == 0): emit (N, 0) Z with zero fabricated structure.
            dbl = no_doublets()
            doublet_prob = dbl["doublet_prob"]
            if empties is not None:
                # one homogeneous population: its lower edge alone bounds the soup
                amb = decontaminate_ambient_spike_slab_streamed(
                    mat_src, phi_cell if mat is mat_src else torch.ones_like(phi_cell), torch.zeros(N_full, dtype=torch.long, device=device), torch.ones(N_full, dtype=torch.float32, device=device),
                    sample_starts, L_eff, theta_g, 1, S, G_act, G_full, active_idx,
                    empties=_as_stack(empties), materialize_clean=materialize_clean,
                )
            else:
                if materialize_clean:
                    X_clean_raw = (_backed_to_clean_csr(X_src) if is_backed else X_src.tocsr()).astype(np.float32).copy()
                    if src_order is not None:
                        X_clean_raw = X_clean_raw[src_order].tocsr()
                else:
                    X_clean_raw = None
                amb = no_soup(X_clean_raw)
            Z_final_ord = spec_raw["Z"]
            self.align_state_ = None
        else:
            # 4. Per-capture-channel PU Doublet Detection on frozen asinh-NB-Pearson basis (in-support BLS MPE)
            if embed_only:
                dbl = no_doublets()
            elif mat_occ is None:
                dbl = score_doublets_nb_pu(mat, phi_s, spec_raw, sample_starts, S, G_act, seed=self.seed, occupancy=occ_t)
            else:
                # Each of 100,000 empty droplets is a cell with a small probability; together they would be taken for hundreds of cells.
                spec_occ = spec_raw | {k: spec_raw[k][occ_keep_t] for k in ("Z", "L")}
                found = score_doublets_nb_pu(mat_occ, phi_s, spec_occ, occ_starts, S, G_act, seed=self.seed, occupancy=occ_t[occ_keep_t])
                dbl = no_doublets() | {"pi_d_batch": found["pi_d_batch"]}
                dbl["log_bf"] = torch.log(occ_t.clamp_min(1e-30)).float()          # of an empty droplet only this is known
                for name in ("doublet_prob", "log_bf"):
                    dbl[name][occ_keep_t] = found[name]
                del spec_occ, found
            doublet_prob = dbl["doublet_prob"]
            singlet_w = (1.0 - doublet_prob).clamp(min=0.05)

            def aligned(Z, n_rounds):
                """``Z`` with the batches aligned by the droplets that hold a cell, and the others placed as ``transform`` places a new droplet."""
                if occ_keep_t is None:
                    return batch_unique_safe_align(Z, b_idx, singlet_w, B, n_rounds=n_rounds, seed=self.seed, return_state=True)
                Z_held, state = batch_unique_safe_align(Z[occ_keep_t], b_occ, singlet_w[occ_keep_t], B, n_rounds=n_rounds, seed=self.seed, return_state=True)
                out = project_align_known_batches(Z, state, b_idx)
                out[occ_keep_t] = Z_held
                return out, state

            def rate_embedding():
                if mat_occ is None:
                    return directmark_rate_svd(
                        mat, phi_cell, L_eff, spec_raw["L_ref"], spec_raw["gene_weight"], K_star, device, seed=self.seed, mode="observed"
                    )
                fit = directmark_rate_svd(
                    mat_occ, phi_cell[occ_keep_t], L_eff[occ_keep_t], spec_raw["L_ref"], spec_raw["gene_weight"], K_star, device, seed=self.seed, mode="observed"
                )
                fit["Z"] = project_directmark_frozen(mat, phi_cell, L_eff, fit["dm_plan"], fit["V"], device)
                fit["U"] = fit["Z"] / fit["S"][None, :]
                return fit

            # The rate embedding depends on raw counts, not the ambient estimate.
            # On CPU release the projected marks before materializing clean counts.
            # Presence (0/1) has no rate beyond the one that its own embedding, which is free of depth already, is about.
            is_presence = spec_raw.get("emb_mode") == "binary_cloglog"
            spec_rate = rate_embedding() if (device.type == "cpu" and not is_presence) else None

            # 5. Ambient RNA (per physical capture channel)
            if embed_only:
                amb = no_soup(None)
            else:
                Z_for_amb = aligned(spec_raw["Z"], 3)[0] if B > 1 else spec_raw["Z"]
                # Droplets without a cell tell what is in the soup, unless the caller did, and are no cell type of their own. (Not where all
                # droplets are alike, above: there, only their depth would tell them from cells, and what they hold is no evidence of soup.)
                drained = False
                if mat_occ is not None and mat is mat_src:
                    totals_ord = cell_totals if row_order is None else cell_totals[row_order]
                    own = _own_empties(mat, sample_starts, occ_keep_np, totals_ord, device)
                    drained = any(e is not None for e in own)
                    if empties is None or isinstance(empties, list):
                        empties = [mine if given is None else given for given, mine in zip(empties or [None] * S, own)]
                amb_mat, amb_starts = (mat_occ, occ_starts) if drained else (mat_src, sample_starts)
                for_amb = (lambda t: t[occ_keep_t]) if drained else (lambda t: t)
                phi_amb = phi_cell if mat is mat_src else torch.ones_like(phi_cell)
                state_amb = sorted_droplets(amb_mat, for_amb(phi_amb), fast_kmeans_anchors(for_amb(Z_for_amb), max(micro_states(stat_n, K_star, 128), K_star + 1), seed=self.seed), theta_g, empties)          # K components tell K + 1 groups apart
                M_amb = int(state_amb.max().item()) + 1
                if mat_stat is not amb_mat:
                    mat_stat.clear_cache()
                release_memory(device)
                amb = decontaminate_ambient_spike_slab_streamed(
                    amb_mat, for_amb(phi_amb), state_amb, for_amb(singlet_w), amb_starts, for_amb(L_eff), theta_g, M_amb, S, G_act, G_full, active_idx,
                    empties=_as_stack(empties), materialize_clean=materialize_clean,
                )
                if drained:
                    amb = _put_back_empty_rows(amb, occ_keep_np, occ_w_np, totals_ord, X_src, src_order, device)
                del Z_for_amb
                release_memory(device)

            # 6. Depth-Invariant Rate Embedding Z_rate (globally centered log1p(X_eff * L_ref / L_eff) weighted
            #    by zero-constant Smyth-2004 gene weights) + Cross-Batch Alignment (decoupled from Z_snr above
            #    so rare-lineage detection and doublet calibration keep homoskedastic SNR while X_meniscus,
            #    transform(), integration, denoise(), and downstream tools get depth-invariant geometry).
            if is_presence:
                spec_raw["dm_plan"] = None
            else:
                spec_rate = spec_rate or rate_embedding()
                spec_raw |= {k: spec_rate.get(k) for k in ("Z", "U", "S", "V", "cm_w", "w_g", "emb_mode", "dm_plan")}
                del spec_rate
            if spec_raw["dm_plan"] is not None:
                _fl_comp = _compile_frozen_query(spec_raw["dm_plan"], spec_raw["V"])
                _z_fl_stat, _fl_st = fit_acquisition_flow(mat_stat, phi_stat, spec_raw["dm_plan"], spec_raw["V"], compiled=_fl_comp)
                if _fl_st is not None:
                    if occ_keep_t is not None:
                        spec_raw["Z"] = project_acquisition_flow_frozen(mat, phi_cell, spec_raw["dm_plan"], spec_raw["V"], _fl_st, compiled=_fl_comp)
                    else:
                        spec_raw["Z"] = _z_fl_stat
                    spec_raw["flow_state"] = _fl_st
            if B > 1:
                release_memory(device)
                Z_final_ord, self.align_state_ = aligned(spec_raw["Z"], 10)
            else:
                Z_final_ord = spec_raw["Z"]
                self.align_state_ = None
        for m in (mat_occ, mat, mat_src):
            if m is not None:
                m.clear_cache()
        release_memory(device)

        # Restore original cell order if sample grouping permuted rows
        if s_inv_order is not None:
            inv_t = torch.as_tensor(s_inv_order, dtype=torch.long, device=device)
            Z_final = Z_final_ord[inv_t]
            spec_raw["Z"] = spec_raw["Z"][inv_t]
            spec_raw["U"] = spec_raw["U"][inv_t]
            spec_raw["L"] = spec_raw["L"][inv_t]
            doublet_prob = doublet_prob[inv_t]
            dbl_log_bf = dbl["log_bf"][inv_t]
            rho_i = amb["ambient_fraction"][inv_t].detach().cpu().numpy().astype(np.float32)
            est_rho_i = amb.get("estimated_ambient_fraction", amb["ambient_fraction"])[inv_t].detach().cpu().numpy().astype(np.float32)
            occ_w_out = occ_w_np[s_inv_order].astype(np.float32)
            X_clean = amb.pop("X_clean")
            X_clean = X_clean[s_inv_order].tocsr() if X_clean is not None else None
        else:
            Z_final = Z_final_ord
            dbl_log_bf = dbl["log_bf"]
            rho_i = amb["ambient_fraction"].detach().cpu().numpy().astype(np.float32)
            est_rho_i = amb.get("estimated_ambient_fraction", amb["ambient_fraction"]).detach().cpu().numpy().astype(np.float32)
            occ_w_out = occ_w_np.astype(np.float32)
            X_clean = amb["X_clean"]
        _lin_sc = getattr(X_src, "_meniscus_linear_row_scale", None)
        if _lin_sc is not None and not round_counts and X_clean is not None and sp.isspmatrix_csr(X_clean) and X_clean.nnz > 0:
            X_clean = X_clean.copy()
            X_clean.data = (X_clean.data * np.repeat(_lin_sc, np.diff(X_clean.indptr))).astype(np.float32)

        if X_clean is not None:
            X_clean.eliminate_zeros()
            if round_counts:
                X_clean = _round_counts(X_clean, self.seed)

        theta_full = np.full(G_full, float(torch.median(theta_g).item()), dtype=np.float32)
        theta_full[active_genes] = theta_g.detach().cpu().numpy()

        def _expand_gene_vec(t_act: torch.Tensor) -> np.ndarray:
            arr = np.zeros(G_full, dtype=np.float32)
            arr[active_genes] = t_act.detach().cpu().numpy().astype(np.float32)
            return arr

        gene_weight_full = _expand_gene_vec(spec_raw["gene_weight"])
        gene_sig_full = _expand_gene_vec(spec_raw["gene_significance"])
        gene_amp_full = _expand_gene_vec(spec_raw["gene_amplitude"])
        gene_fwin_full = _expand_gene_vec(spec_raw["gene_within_batch_share"])
        gene_svd_scale_full = _expand_gene_vec(spec_raw["w_g"])

        # Freeze reference state for exact zero-drift online transform() and save()/load()
        self.spec_state_ = {k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in spec_raw.items()}
        # Prepared from the fitted gains and loadings, never from query rows.
        self._query_response_ = None
        self.active_genes_ = active_genes
        self.n_vars_full_ = G_full
        self.var_names_ = np.asarray(adata.var_names, dtype=str) if is_ad else None
        self.var_ids_ = np.asarray(adata.var["gene_id"].astype(str), dtype=str) if (is_ad and "gene_id" in adata.var.columns) else None
        self.theta_g_ = theta_g.detach()
        self.theta_full_ = theta_full
        self.ambient_fraction_, self.estimated_ambient_fraction_ = (None, None) if embed_only else (rho_i, est_rho_i)
        self._fit_csr_fp_ = (
            _fingerprint_from_row_vecs(N_full, G_full, bk_nz, cell_totals, bk_row_colw)
            if is_backed
            else _fingerprint_from_row_vecs(N_full, G_full, X_src.nnz, cell_totals, row_colw)
            if packed is not None
            else (_csr_row_fingerprint(X_src, cell_totals) if sp.issparse(X_src) else None)
        )
        self._fit_clean_fp_ = _csr_row_fingerprint(X_clean) if (X_clean is not None and sp.issparse(X_clean)) else None
        self.gene_weight_ = gene_weight_full
        self.gene_significance_ = gene_sig_full
        self.gene_amplitude_ = gene_amp_full
        self.gene_within_batch_share_ = gene_fwin_full
        self.gene_svd_scale_ = gene_svd_scale_full
        self.phi_s_ = phi_s.detach().cpu().numpy().astype(np.float32)
        # Backward-compatible phi_b_ mapping (equals phi_s_ when sample == batch; median per batch otherwise)
        if sample_key is None and sample_idx is None:
            self.phi_b_ = self.phi_s_.copy()
        else:
            phi_b_arr = np.ones(B, dtype=np.float32)
            for b in range(B):
                mb = batch_idx_np == b
                if np.any(mb):
                    phi_b_arr[b] = float(np.median(self.phi_s_[sample_idx_np[mb]]))
            self.phi_b_ = phi_b_arr
        self.p_amb_ = amb["p_amb"].detach()
        self.K_star_ = K_star
        self.K_raw_ = K_raw
        self.has_latent_structure_ = has_latent_structure
        self.M_lin_ = amb["M_lin"]
        self.Z_ref_ = Z_final.detach()
        self._ood_ref_state_ = None
        if K_star > 0 and N_full >= 4:
            # What a new cell is compared with are the droplets that hold a cell, as if they alone had been fitted.
            held_ref = None if occ_keep_t is None else occ_keep_t if s_inv_order is None else occ_keep_t[inv_t]
            of_cells = lambda t, rows: t if rows is None else t[rows]
            k_loc = min(15, stat_n - 1)
            self_pos_r = torch.arange(stat_n, dtype=torch.long, device=device)
            Z_ref_f = of_cells(self.Z_ref_, held_ref)
            ivf_z_tmp = build_ivf_index(Z_ref_f, seed=self.seed) if stat_n > 50_000 else None
            d_loc_z, _ = gpu_batched_knn(Z_ref_f, Z_ref_f, k=k_loc, self_ref_pos=self_pos_r, ivf_index=ivf_z_tmp)
            d_ref_local = d_loc_z.mean(dim=1).clamp(min=1e-6)
            if B > 1 and spec_raw.get("Z") is not None:
                Z_raw_f = of_cells(spec_raw["Z"].detach(), held_ref)
                ivf_r_tmp = build_ivf_index(Z_raw_f, seed=self.seed) if stat_n > 50_000 else None
                d_loc_raw, _ = gpu_batched_knn(Z_raw_f, Z_raw_f, k=k_loc, self_ref_pos=self_pos_r, ivf_index=ivf_r_tmp)
                d_raw_ref_local = d_loc_raw.mean(dim=1).clamp(min=1e-6)
            else:
                d_raw_ref_local = d_ref_local

            Z_ood_src = (spec_raw["Z"].detach()[s_order] if s_order is not None else spec_raw["Z"].detach()) if (B > 1 and spec_raw.get("Z") is not None) else Z_final_ord
            Z_ood_src = of_cells(Z_ood_src, occ_keep_t)
            M_ood = min(32, max(2, (int(K_star) + 2) * min(B, 4)), max(2, stat_n // 15))
            c_ood_ord = fast_kmeans_anchors(Z_ood_src, M_ood, seed=self.seed)
            Y_ood = torch.zeros((M_ood, G_act), dtype=torch.float64, device=device)
            L_ref_tot_ord = torch.zeros(stat_n, dtype=torch.float64, device=device)
            for _r0, _r1, _rl, _cl, _vl in mat_stat.iter_blocks():
                if _rl.numel() == 0:
                    continue
                _rg = _rl.long() + _r0
                _vd = _vl.double()
                L_ref_tot_ord.scatter_add_(0, _rg, _vd)
                Y_ood.view(-1).scatter_add_(0, c_ood_ord[_rg] * G_act + _cl.long(), _vd)
            c_sum = Y_ood.sum(dim=1)
            keep_c = c_sum > 0.0
            P_ref_k = (Y_ood[keep_c] / c_sum[keep_c, None].clamp_min(1.0)).float()
            M_keep = int(P_ref_k.shape[0])
            sqrt_P_k = torch.sqrt(P_ref_k.clamp(min=0.0))
            bc_ref = torch.zeros((stat_n, M_keep), dtype=torch.float32, device=device)
            for _r0, _r1, _rl, _cl, _vl in mat_stat.iter_blocks():
                _nb = int(_rl.numel())
                if _nb == 0:
                    continue
                for _p0 in range(0, _nb, 1_000_000):
                    _p1 = min(_nb, _p0 + 1_000_000)
                    _rg = _rl[_p0:_p1].long() + _r0
                    _sw = torch.sqrt((_vl[_p0:_p1].double() / L_ref_tot_ord[_rg].clamp_min(1.0)).clamp(min=0.0)).float()
                    bc_ref.index_add_(0, _rg, _sw[:, None] * sqrt_P_k[:, _cl[_p0:_p1].long()].T)
            k_best_r = torch.argmax(bc_ref, dim=1)
            bc_best_r = bc_ref[torch.arange(stat_n, device=device), k_best_r].clamp(0.0, 1.0)
            L_eff_r = (L_ref_tot_ord / phi_stat.double().clamp_min(1e-6)).clamp_min(1.0).float()
            e_pois_r = torch.empty(stat_n, dtype=torch.float32, device=device)
            for _s0 in range(0, stat_n, 2048):
                _e0 = min(stat_n, _s0 + 2048)
                _pk = P_ref_k[k_best_r[_s0:_e0]]
                _le = L_eff_r[_s0:_e0, None]
                e_pois_r[_s0:_e0] = (_pk / (8.0 * _le * _pk + 1.0)).sum(dim=1)
            h_ex_r = (1.0 - bc_best_r) - e_pois_r
            h_med_k = torch.zeros(M_keep, dtype=torch.float32, device=device)
            h_mad_k = torch.full((M_keep,), 0.02, dtype=torch.float32, device=device)
            g_mad = float((torch.median(torch.abs(h_ex_r - torch.median(h_ex_r))) * 1.4826).clamp(min=0.005).item())
            for _km in range(M_keep):
                _mk = k_best_r == _km
                if int(_mk.sum().item()) >= 5:
                    _hv = h_ex_r[_mk]
                    _hm = torch.median(_hv)
                    h_med_k[_km] = _hm
                    h_mad_k[_km] = (torch.median(torch.abs(_hv - _hm)) * 1.4826).clamp(min=max(0.005, 0.25 * g_mad))
                else:
                    h_med_k[_km] = torch.median(h_ex_r)
                    h_mad_k[_km] = max(0.005, g_mad)
            if held_ref is not None:                                           # a droplet without a cell is as far as can be from a cell
                d_ref_local, d_raw_ref_local = (torch.full((N_full,), math.inf, device=device).masked_scatter_(held_ref, d) for d in (d_ref_local, d_raw_ref_local))
            self._ood_ref_state_ = {
                "d_ref_local": d_ref_local.detach(),
                "d_raw_ref_local": d_raw_ref_local.detach(),
                "P_ref_k": P_ref_k.detach(),
                "h_med_k": h_med_k.detach(),
                "h_mad_k": h_mad_k.detach(),
            }
            del Y_ood, sqrt_P_k, bc_ref, d_loc_z
        self.batch_idx_fit_ = batch_idx_np
        self.batch_label_map_ = batch_lmap
        self.sample_idx_fit_ = sample_idx_np
        self.sample_label_map_ = sample_lmap
        eff_batch_key = batch_key if (is_ad and batch_idx is None) else None
        self.batch_key_ = eff_batch_key
        self.sample_key_ = (sample_key if (is_ad and sample_key is not None) else eff_batch_key) if sample_idx is None else None
        self._ivf_raw_ref_ = None
        self._ivf_z_ref_ = None
        self.fitted_ = True

        self.occupancy_ = occ_w_out
        Z_np = np.ascontiguousarray(Z_final.detach().cpu().numpy(), dtype=np.float32)
        if embed_only:
            return Z_np, occ_w_out, (occ_w_out < 0.5) | (cell_totals <= 0)
        dbl_prob_np = doublet_prob.detach().cpu().numpy().astype(np.float32)
        dbl_score_np = dbl_log_bf.detach().cpu().numpy().astype(np.float32)
        pred_dbl_np = dbl_prob_np >= 0.5
        n_raw_bc = int(len(rho_i))
        n_occ_bc = int(np.sum(occ_w_out >= 0.5))
        n_emp_bc = int(n_raw_bc - n_occ_bc)
        if occ_active and n_raw_bc > 0 and (n_emp_bc / float(n_raw_bc)) >= 0.05:
            warnings.warn(
                f"Meniscus detected {n_emp_bc:,} / {n_raw_bc:,} ({100.0 * n_emp_bc / n_raw_bc:.1f}%) likely empty barcodes "
                "(see obs['meniscus_is_empty'] and obs['meniscus_occupancy'] / 'occupancy_weights'); spectral and doublet calibration focused on occupied droplets.",
                UserWarning,
                stacklevel=3,
            )
        n_dbl_removed = int(np.sum(pred_dbl_np))
        tot_umi_f64 = float(np.sum(cell_totals.astype(np.float64)))
        amb_umi_frac = float(np.sum(rho_i.astype(np.float64) * cell_totals.astype(np.float64)) / max(tot_umi_f64, 1.0))

        # Reactive Merkle provenance (< 1 ms, zero extra matrix pass, HDF5-safe strings)
        up_prov = ""
        if is_ad:
            records = [adata.uns.get(key) for key in ("vernier_provenance", "vernier")]
            shas = [r.get("provenance_sha256") for r in records if isinstance(r, Mapping)] + [adata.uns.get("provenance_sha256")]
            up_prov = next((sha for sha in shas if isinstance(sha, str) and sha), "")
        from . import __version__ as _meniscus_ver
        _nnz_prov = int(X_src.nnz) if sp.issparse(X_src) or packed is not None else int(n_raw_bc * G_full)
        _prov_payload = f"{up_prov}|meniscus:{_meniscus_ver}|{N_full}x{G_full}:{_nnz_prov}:{tot_umi_f64:.6f}|{n_occ_bc}|{n_dbl_removed}|{amb_umi_frac:.8f}"
        meniscus_prov = hashlib.sha256(_prov_payload.encode("utf-8")).hexdigest()

        is_empty_np = (occ_w_out < 0.5) | (cell_totals <= 0)  # a barcode without a molecule is empty whatever its sample looks like
        if is_ad:
            if on_disk:
                adata = _on_disk_view(adata)
            adata.obsm["X_meniscus"] = Z_np
            if X_clean is not None:
                adata.layers["meniscus_clean"] = X_clean
            adata.obs["meniscus_ambient_fraction"] = rho_i
            adata.obs["meniscus_estimated_ambient_fraction"] = est_rho_i
            adata.obs["meniscus_occupancy"] = occ_w_out
            adata.obs["meniscus_is_empty"] = is_empty_np
            adata.obs["meniscus_doublet_prob"] = dbl_prob_np
            adata.obs["meniscus_predicted_doublet"] = pred_dbl_np
            adata.obs["meniscus_doublet_score"] = dbl_score_np
            adata.var["meniscus_theta"] = theta_full
            adata.var["meniscus_gene_weight"] = gene_weight_full
            adata.var["meniscus_gene_significance"] = gene_sig_full
            adata.var["meniscus_gene_amplitude"] = gene_amp_full
            adata.var["meniscus_gene_within_batch_share"] = gene_fwin_full
            adata.var["meniscus_gene_svd_scale"] = gene_svd_scale_full
            adata.uns["meniscus"] = {
                "K_star": int(K_star),
                "K_raw": int(K_raw),
                "has_latent_structure": bool(has_latent_structure),
                "n_selected_genes": int(spec_raw["n_selected_genes"]),
                "M_lin": int(amb["M_lin"]),
                "phi_b": self.phi_b_.tolist(),
                "phi_s": self.phi_s_.tolist(),
                "pi_d_batch": dbl["pi_d_batch"].detach().cpu().numpy().tolist(),
                "n_raw_barcodes": n_raw_bc,
                "n_occupied_barcodes": n_occ_bc,
                "n_called_singlets": int(n_raw_bc - n_dbl_removed),
                "n_doublets_removed": n_dbl_removed,
                "ambient_umi_frac": amb_umi_frac,
                "upstream_provenance_sha256": up_prov,
                "meniscus_provenance_sha256": meniscus_prov,
            }
            if not on_disk:
                return adata

        arrays = {
            "Z": Z_np,
            "X_clean": X_clean,
            "ambient_fraction": rho_i,
            "estimated_ambient_fraction": est_rho_i,
            "occupancy_weights": occ_w_out,
            "is_empty": is_empty_np,
            "doublet_prob": dbl_prob_np,
            "predicted_doublet": pred_dbl_np,
            "doublet_log_bf": dbl_score_np,
            "pi_d_batch": dbl["pi_d_batch"].detach().cpu().numpy(),
            "theta_g": theta_full,
            "gene_weight": gene_weight_full,
            "gene_significance": gene_sig_full,
            "gene_amplitude": gene_amp_full,
            "gene_within_batch_share": gene_fwin_full,
            "gene_svd_scale": gene_svd_scale_full,
            "phi_b": self.phi_b_,
            "phi_s": self.phi_s_,
            "K_star": int(K_star),
            "K_raw": int(K_raw),
            "has_latent_structure": bool(has_latent_structure),
            "n_selected_genes": int(spec_raw["n_selected_genes"]),
            "M_lin": int(amb["M_lin"]),
            "n_raw_barcodes": n_raw_bc,
            "n_occupied_barcodes": n_occ_bc,
            "n_called_singlets": int(n_raw_bc - n_dbl_removed),
            "n_doublets_removed": n_dbl_removed,
            "ambient_umi_frac": amb_umi_frac,
            "upstream_provenance_sha256": up_prov,
            "meniscus_provenance_sha256": meniscus_prov,
        }
        return BackedResult(adata, arrays) if is_ad else arrays

    def transform(
        self,
        data_new: Any,
        layer: str | None = None,
        unseen_batch: bool = False,
        copy: bool = False,
        sample_key: str | None = None,
        sample_idx: Any | None = None,
        batch_key: str | None = None,
        batch_idx: Any | None = None,
    ) -> Any:
        """Composition-safe zero-drift online projection onto the frozen Anscombe-NB basis.

        When ``unseen_batch=True``, skips reference batch-offset interpolation and does not
        subtract cohort mean, keeping single-cell-type queries safe from collapsing to zero.
        """
        with thread_budget(self.n_threads), _cuda_deterministic_scope(self.device):
            return self._transform_impl(
                data_new,
                layer=layer,
                unseen_batch=unseen_batch,
                copy=copy,
                sample_key=sample_key,
                sample_idx=sample_idx,
                batch_key=batch_key,
                batch_idx=batch_idx,
            )

    def _reference_cells(self) -> torch.Tensor | None:
        """Rows of the fitted data that new cells are compared with; None: all. Droplets found empty have no finite distance to a cell."""
        finite = torch.isfinite((getattr(self, "_ood_ref_state_", None) or {}).get("d_ref_local", torch.zeros(1)))
        return None if bool(finite.all()) else torch.nonzero(finite).squeeze(1)

    def _transform_impl(
        self,
        data_new: Any,
        layer: str | None = None,
        unseen_batch: bool = False,
        copy: bool = False,
        sample_key: str | None = None,
        sample_idx: Any | None = None,
        batch_key: str | None = None,
        batch_idx: Any | None = None,
    ) -> Any:
        if not self.fitted_:
            raise RuntimeError("Meniscus instance is not fitted yet. Call fit_transform first.")

        data_new, from_path = _coerce_input(data_new, layer)
        is_ad = _is_anndata(data_new)
        if is_ad:
            data_new, layer = _take_raw(data_new, layer)
        if is_ad and from_path:
            data_new = _align_query_anndata_genes(data_new, self.var_names_, getattr(self, "var_ids_", None))
        is_backed = False
        if is_ad:
            is_backed = bool(getattr(data_new, "isbacked", False))
            adata_q = data_new.copy() if (copy and not is_backed) else data_new
            X_in = adata_q.layers[layer] if layer is not None else adata_q.X
            X_src = (_backed_maybe_recover_linear(X_in, warn=False)[0] if (is_backed or _is_backed_matrix(X_in)) else _to_clean_csr(X_in))
        else:
            adata_q = None
            X_src = (_backed_maybe_recover_linear(data_new, warn=False)[0] if _is_backed_matrix(data_new) else _to_clean_csr(data_new))

        X_src = getattr(X_src, "_meniscus_log1p_mol_csr", X_src)

        if int(X_src.shape[1]) != self.n_vars_full_:
            raise ValueError(
                f"Expected {self.n_vars_full_} genes matching fit_transform, got {X_src.shape[1]}"
            )
        if is_ad and self.var_names_ is not None:
            q_names = np.asarray(adata_q.var_names, dtype=str)
            if not np.array_equal(q_names, self.var_names_):
                raise ValueError("Query AnnData var_names do not match fit_transform gene order; align genes first.")

        device = self.device
        N_q = int(X_src.shape[0])
        mat_q = RowBlockMatrix(X_src, device=device, active_genes=self.active_genes_)
        n_act = mat_q.n_vars

        def _estimate_per_cell_phi(mat_sub: RowBlockMatrix) -> torch.Tensor:
            n_sub = mat_sub.n_obs
            phi_init = max(1.0, float(np.median(self.phi_s_))) if len(self.phi_s_) > 0 else 1.0
            if n_sub == 0:
                return torch.ones(0, dtype=torch.float32, device=device)
            ood_st = getattr(self, "_ood_ref_state_", None)
            P_k = ood_st["P_ref_k"] if (ood_st is not None and "P_ref_k" in ood_st) else self.spec_state_["p_glob"][None, :]
            sqrt_Pk = torch.sqrt(P_k.clamp(min=0.0))
            th = max(float(self.spec_state_.get("th_med", 10.0)), 1.0)
            L_raw_sub = torch.zeros(n_sub, dtype=torch.float64, device=device)
            n_det_sub = torch.zeros(n_sub, dtype=torch.float32, device=device)
            for r0, r1, rl, cl, vl in mat_sub.iter_blocks():
                if rl.numel() > 0:
                    rg = rl.long() + r0
                    L_raw_sub.scatter_add_(0, rg, vl.double())
                    n_det_sub.scatter_add_(0, rg, (vl > 0).float())
            # Slabbed (<= 1M nnz) scale-invariant Hellinger nearest reference cluster
            bc_sub = torch.zeros((n_sub, int(P_k.shape[0])), dtype=torch.float32, device=device)
            for r0, r1, rl, cl, vl in mat_sub.iter_blocks():
                nb = int(rl.numel())
                if nb == 0:
                    continue
                for p0 in range(0, nb, 1_000_000):
                    p1 = min(nb, p0 + 1_000_000)
                    rg = rl[p0:p1].long() + r0
                    sw = torch.sqrt((vl[p0:p1].double() / L_raw_sub[rg].clamp_min(1.0)).clamp(min=0.0)).float()
                    bc_sub.index_add_(0, rg, sw[:, None] * sqrt_Pk[:, cl[p0:p1].long()].T)
            k_cell = torch.argmax(bc_sub, dim=1)
            del bc_sub, sqrt_Pk

            # Vectorized 16-step bisection solving E[N_det | phi] == N_det_i under NB(L_raw * P_k* / phi, th_med):
            # strictly monotone unique root, exact scale equivariance phi(c * x) == c * phi(x) for all c >= 1.
            phi_out = torch.full((n_sub,), phi_init, dtype=torch.float32, device=device)
            L_f32 = L_raw_sub.float()
            for s0 in range(0, n_sub, 1024):
                e0 = min(n_sub, s0 + 1024)
                pk_s = P_k[k_cell[s0:e0]]
                m_ig = L_f32[s0:e0, None] * pk_s
                nd_s = n_det_sub[s0:e0]
                lo = torch.zeros(e0 - s0, dtype=torch.float32, device=device)
                hi = torch.full((e0 - s0,), 12.0, dtype=torch.float32, device=device)
                for _ in range(16):
                    mid = 0.5 * (lo + hi)
                    inv_sc = torch.exp2(-mid) / th
                    e_det = (1.0 - torch.pow(1.0 + m_ig * inv_sc[:, None], -th)).sum(dim=1)
                    go_up = e_det > nd_s
                    lo = torch.where(go_up, mid, lo)
                    hi = torch.where(go_up, hi, mid)
                phi_est = torch.exp2(0.5 * (lo + hi)).clamp(min=1.0)
                phi_out[s0:e0] = torch.where(nd_s > 0.0, phi_est, torch.full_like(phi_est, phi_init))
            return phi_out

        def _unlabeled_phi(mat_sub: RowBlockMatrix) -> torch.Tensor:
            if (not unseen_batch) and len(self.phi_s_) == 1:
                return torch.full((mat_sub.n_obs,), float(self.phi_s_[0]), dtype=torch.float32, device=device)
            return _estimate_per_cell_phi(mat_sub)

        # Resolve per-cell PCR amplification factor phi_q so asinh-NB-Pearson projection matches fit() molecule scale:
        #   1) Known sample/batch labels -> fitted phi_s_/phi_b_ (unseen labels per sample; missing labels per cell);
        #   2) Single-sample reference (when unseen_batch=False) -> exact fitted phi_s_[0];
        #   3) Unseen cohort or unlabeled multi-sample query -> per-cell phi_q on query counts.
        q_labels = None
        use_batch_map = False
        if not unseen_batch:
            if sample_idx is not None:
                q_labels = np.asarray(sample_idx)
            elif batch_idx is not None:
                q_labels = np.asarray(batch_idx)
                use_batch_map = True
            elif is_ad:
                if sample_key is not None:
                    if sample_key not in adata_q.obs.columns:
                        raise KeyError(f"sample_key '{sample_key}' not found in adata.obs")
                    q_labels = np.asarray(adata_q.obs[sample_key])
                elif batch_key is not None:
                    if batch_key not in adata_q.obs.columns:
                        raise KeyError(f"batch_key '{batch_key}' not found in adata.obs")
                    q_labels = np.asarray(adata_q.obs[batch_key])
                    use_batch_map = True
                else:
                    eff_key = getattr(self, "sample_key_", None)
                    if eff_key is not None and eff_key in adata_q.obs.columns:
                        q_labels = np.asarray(adata_q.obs[eff_key])
                    else:
                        eff_bkey = getattr(self, "batch_key_", None)
                        if eff_bkey is not None and eff_bkey in adata_q.obs.columns:
                            q_labels = np.asarray(adata_q.obs[eff_bkey])
                            use_batch_map = True
            if q_labels is not None and (q_labels.ndim != 1 or q_labels.shape[0] != N_q):
                raise ValueError(f"Label array must be 1-D of length {N_q}, got shape {q_labels.shape}")

        def _lookup_label(raw_lbl, lmap_d, str_lmap_d):
            vid = lmap_d.get(raw_lbl)
            if vid is None:
                vid = str_lmap_d.get(str(raw_lbl))
            if vid is None and isinstance(raw_lbl, (float, np.floating)) and float(raw_lbl).is_integer():
                i_lbl = int(raw_lbl)
                vid = lmap_d.get(i_lbl)
                if vid is None:
                    vid = str_lmap_d.get(str(i_lbl))
            return vid

        # Resolve & strictly validate batch labels for multi-batch alignment BEFORE K_star == 0 / N_q == 0 returns!
        b_raw_align = None
        if not unseen_batch:
            same_bs_axis = (
                getattr(self, "batch_label_map_", None) == getattr(self, "sample_label_map_", None)
                and getattr(self, "sample_key_", None) == getattr(self, "batch_key_", None)
            )
            if batch_idx is not None:
                b_raw_align = np.asarray(batch_idx)
                if b_raw_align.ndim != 1 or b_raw_align.shape[0] != N_q:
                    raise ValueError(f"batch_idx must be 1-D of length {N_q}, got shape {b_raw_align.shape}")
            elif batch_key is not None and is_ad:
                if batch_key not in adata_q.obs.columns:
                    raise KeyError(f"batch_key '{batch_key}' not found in adata.obs")
                b_raw_align = np.asarray(adata_q.obs[batch_key])
            elif is_ad and ((sample_key is None and sample_idx is None) or not same_bs_axis):
                eff_bkey = getattr(self, "batch_key_", None)
                if eff_bkey is not None and eff_bkey in adata_q.obs.columns:
                    b_raw_align = np.asarray(adata_q.obs[eff_bkey])
            elif q_labels is not None and same_bs_axis:
                b_raw_align = q_labels

        if self.K_star_ == 0 or N_q == 0:
            Z_q_np = np.empty((N_q, self.K_star_), dtype=np.float32)
            ood_score = np.zeros(N_q, dtype=np.float32)
            if is_ad and not is_backed:
                adata_q.obsm["X_meniscus"] = Z_q_np
                adata_q.obs["meniscus_ood_distance"] = ood_score
                return adata_q
            return {"Z": Z_q_np, "ood_distance": ood_score}

        lmap = (getattr(self, "batch_label_map_", None) if use_batch_map else getattr(self, "sample_label_map_", None)) or {}
        phi_ref = getattr(self, "phi_b_", None) if use_batch_map else getattr(self, "phi_s_", None)
        phi_q = torch.ones(N_q, dtype=torch.float32, device=device)
        if q_labels is not None and not unseen_batch and len(lmap) > 0 and phi_ref is not None:
            str_lmap = {str(k): v for k, v in lmap.items()}
            unseen_mask = np.zeros(N_q, dtype=bool)
            missing_mask = np.zeros(N_q, dtype=bool)
            for i_row, raw_lbl in enumerate(q_labels):
                if raw_lbl is None or (isinstance(raw_lbl, (float, np.floating)) and math.isnan(float(raw_lbl))) or type(raw_lbl).__name__ == "NAType":
                    missing_mask[i_row] = True
                    continue
                sid = _lookup_label(raw_lbl, lmap, str_lmap)
                if sid is not None and 0 <= sid < len(phi_ref):
                    phi_q[i_row] = float(phi_ref[sid])
                else:
                    unseen_mask[i_row] = True
            if np.any(unseen_mask):
                u_idx = np.flatnonzero(unseen_mask)
                _, u_codes = np.unique([str(x) for x in q_labels[u_idx]], return_inverse=True)
                u_codes = u_codes.astype(np.int64)
                n_u = int(u_codes.max()) + 1
                u_ord, _, u_starts = build_group_order(u_codes, n_u)
                mat_u = RowBlockMatrix(X_src, device=device, active_genes=self.active_genes_, row_order=u_idx[u_ord])
                phi_u = estimate_batch_pcr_factor(mat_u, u_starts, n_u, n_act)
                phi_q[torch.as_tensor(u_idx, dtype=torch.long, device=device)] = phi_u[torch.as_tensor(u_codes, dtype=torch.long, device=device)]
            if np.any(missing_mask):
                m_idx = np.flatnonzero(missing_mask)
                mat_m = RowBlockMatrix(X_src, device=device, active_genes=self.active_genes_, row_order=m_idx)
                phi_q[torch.as_tensor(m_idx, dtype=torch.long, device=device)] = _unlabeled_phi(mat_m)
        else:
            phi_q = _unlabeled_phi(mat_q)

        if self.spec_state_.get("emb_mode") == "rate_log1p" and self.spec_state_.get("dm_plan") is not None:
            L_q = torch.zeros(mat_q.n_obs, dtype=torch.float64, device=device)
            for _r0, _r1, _rl, _cl, _vl in mat_q.iter_blocks():
                if _rl.numel() > 0:
                    L_q.index_add_(0, _rl.long() + _r0, _vl.double())
            L_q_eff = (L_q / phi_q.double().clamp(min=1e-12)).clamp(min=1.0)
            _dm_plan = self.spec_state_["dm_plan"]
            _fl_st = self.spec_state_.get("flow_state")
            if _fl_st is not None:
                if getattr(self, "_query_response_", None) is None:
                    self._query_response_ = _compile_frozen_query(_dm_plan, self.spec_state_["V"])
                Z_q = project_acquisition_flow_frozen(
                    mat_q, phi_q, _dm_plan, self.spec_state_["V"], _fl_st, compiled=self._query_response_
                )
            else:
                _t_log_q = L_q_eff.double().clamp(min=1e-6).log()
                _need_oor = bool(((_t_log_q < _dm_plan["lo"] - 1e-9) | (_t_log_q > _dm_plan["hi"] + 1e-9)).any().item())
                if _need_oor and getattr(self, "_query_response_", None) is None:
                    self._query_response_ = _compile_frozen_query(_dm_plan, self.spec_state_["V"])
                Z_q = project_directmark_frozen(
                    mat_q, phi_q, L_q_eff, _dm_plan, self.spec_state_["V"], device,
                    compiled=getattr(self, "_query_response_", None),
                )
        else:
            Z_q, _ = project_anscombe_nb_frozen(mat_q, self.spec_state_, phi_cell=phi_q)
        align_st = getattr(self, "align_state_", None)
        Z_raw_ref = self.spec_state_.get("Z")
        Z_ref, ref_scale, with_cell = self.Z_ref_, getattr(self, "_ood_ref_state_", None), self._reference_cells()
        if with_cell is not None:
            Z_ref, Z_raw_ref = Z_ref[with_cell], None if Z_raw_ref is None else Z_raw_ref[with_cell]
            ref_scale = {k: ref_scale[k][with_cell] for k in ("d_ref_local", "d_raw_ref_local")}
        if not unseen_batch and len(self.phi_b_) > 1:
            kb_np = np.full(N_q, -1, dtype=np.int64)
            if b_raw_align is not None and align_st is not None:
                blmap = getattr(self, "batch_label_map_", None) or {}
                str_blmap = {str(k): v for k, v in blmap.items()}
                for i_row, raw_lbl in enumerate(b_raw_align):
                    if raw_lbl is None or (isinstance(raw_lbl, (float, np.floating)) and math.isnan(float(raw_lbl))) or type(raw_lbl).__name__ == "NAType":
                        continue
                    bid = _lookup_label(raw_lbl, blmap, str_blmap)
                    if bid is not None and 0 <= bid < len(self.phi_b_):
                        kb_np[i_row] = int(bid)

            known_m = kb_np >= 0
            unlbl_m = ~known_m
            ood_t = torch.empty(N_q, dtype=torch.float32, device=device)
            if np.any(known_m) and align_st is not None:
                Z_q = project_align_known_batches(
                    Z_q, align_st, torch.as_tensor(kb_np, dtype=torch.long, device=device)
                )
            if np.any(unlbl_m) and Z_raw_ref is not None:
                u_idx_t = torch.as_tensor(np.flatnonzero(unlbl_m), dtype=torch.long, device=device)
                Z_qu = Z_q[u_idx_t]
                if Z_raw_ref.shape[0] > 50_000 and Z_qu.shape[0] > 512 and getattr(self, "_ivf_raw_ref_", None) is None:
                    self._ivf_raw_ref_ = build_ivf_index(Z_raw_ref, seed=self.seed)
                d_qu, nbr_raw = gpu_batched_knn(
                    Z_qu, Z_raw_ref, k=min(15, Z_raw_ref.shape[0]), ivf_index=getattr(self, "_ivf_raw_ref_", None)
                )
                k_eff = d_qu.shape[1]
                sig_col = min(k_eff - 1, k_eff // 2)
                sig = d_qu[:, sig_col : sig_col + 1].clamp(min=1e-4)
                w_loc = torch.exp(-0.5 * (d_qu / sig) ** 2)
                w_loc = w_loc / w_loc.sum(dim=1, keepdim=True).clamp(min=1e-8)
                delta_ref = Z_ref - Z_raw_ref
                Z_shift = torch.empty_like(Z_qu)
                for s0 in range(0, Z_qu.shape[0], 2048):
                    e0 = min(Z_qu.shape[0], s0 + 2048)
                    Z_shift[s0:e0] = (w_loc[s0:e0, :, None] * delta_ref[nbr_raw[s0:e0]]).sum(dim=1)
                Z_q[u_idx_t] = Z_qu + Z_shift
                if ref_scale is not None and "d_raw_ref_local" in ref_scale:
                    loc_r = _row_median(ref_scale["d_raw_ref_local"][nbr_raw]).clamp(min=1e-6)
                    ood_t[u_idx_t] = d_qu.mean(dim=1) / loc_r
                else:
                    ood_t[u_idx_t] = d_qu.mean(dim=1)
            other_m = (~unlbl_m) if Z_raw_ref is not None else np.ones(N_q, dtype=bool)
            if np.any(other_m):
                o_idx_t = torch.as_tensor(np.flatnonzero(other_m), dtype=torch.long, device=device)
                Z_qo = Z_q[o_idx_t]
                if Z_ref.shape[0] > 50_000 and Z_qo.shape[0] > 512 and getattr(self, "_ivf_z_ref_", None) is None:
                    self._ivf_z_ref_ = build_ivf_index(Z_ref, seed=self.seed)
                d_qo, nbr_o = gpu_batched_knn(
                    Z_qo, Z_ref, k=min(15, Z_ref.shape[0]), ivf_index=getattr(self, "_ivf_z_ref_", None)
                )
                if ref_scale is not None and "d_ref_local" in ref_scale:
                    loc_o = _row_median(ref_scale["d_ref_local"][nbr_o]).clamp(min=1e-6)
                    ood_t[o_idx_t] = d_qo.mean(dim=1) / loc_o
                else:
                    ood_t[o_idx_t] = d_qo.mean(dim=1)
        else:
            use_raw_sp = bool(unseen_batch and len(self.phi_b_) > 1 and Z_raw_ref is not None)
            ref_sp = Z_raw_ref if use_raw_sp else Z_ref
            ivf_attr = "_ivf_raw_ref_" if use_raw_sp else "_ivf_z_ref_"
            if ref_sp.shape[0] > 50_000 and Z_q.shape[0] > 512 and getattr(self, ivf_attr, None) is None:
                setattr(self, ivf_attr, build_ivf_index(ref_sp, seed=self.seed))
            d_q, nbr_q = gpu_batched_knn(
                Z_q, ref_sp, k=min(15, ref_sp.shape[0]), ivf_index=getattr(self, ivf_attr, None)
            )
            loc_key = "d_raw_ref_local" if use_raw_sp else "d_ref_local"
            if ref_scale is not None and loc_key in ref_scale:
                loc_q = _row_median(ref_scale[loc_key][nbr_q]).clamp(min=1e-6)
                ood_t = d_q.mean(dim=1) / loc_q
            else:
                ood_t = d_q.mean(dim=1)

        ood_st = getattr(self, "_ood_ref_state_", None)
        if ood_st is not None and "P_ref_k" in ood_st:
            P_ref_k = ood_st["P_ref_k"]
            sqrt_Pk = torch.sqrt(P_ref_k.clamp(min=0.0))
            if sp.issparse(X_src):
                L_tot_q = torch.as_tensor(np.asarray(X_src.sum(axis=1)).ravel(), dtype=torch.float64, device=device).clamp_min(1.0)
            else:
                L_tot_q = torch.zeros(N_q, dtype=torch.float64, device=device)
                mat_full_q = RowBlockMatrix(X_src, device=device)
                for _r0, _r1, _rl, _cl, _vl in mat_full_q.iter_blocks():
                    if _rl.numel() > 0:
                        L_tot_q.scatter_add_(0, _rl.long() + _r0, _vl.double())
                L_tot_q = L_tot_q.clamp_min(1.0)
            bc_q = torch.zeros((N_q, int(P_ref_k.shape[0])), dtype=torch.float32, device=device)
            for _r0, _r1, _rl, _cl, _vl in mat_q.iter_blocks():
                _nb = int(_rl.numel())
                if _nb == 0:
                    continue
                for _p0 in range(0, _nb, 1_000_000):
                    _p1 = min(_nb, _p0 + 1_000_000)
                    _rg = _rl[_p0:_p1].long() + _r0
                    _sw = torch.sqrt((_vl[_p0:_p1].double() / L_tot_q[_rg]).clamp(min=0.0)).float()
                    bc_q.index_add_(0, _rg, _sw[:, None] * sqrt_Pk[:, _cl[_p0:_p1].long()].T)
            k_bq = torch.argmax(bc_q, dim=1)
            bc_bq = bc_q[torch.arange(N_q, device=device), k_bq].clamp(0.0, 1.0)
            L_eff_q = (L_tot_q / phi_q.double().clamp_min(1e-6)).clamp_min(1.0).float()
            e_pois_q = torch.empty(N_q, dtype=torch.float32, device=device)
            for _s0 in range(0, N_q, 2048):
                _e0 = min(N_q, _s0 + 2048)
                _pk = P_ref_k[k_bq[_s0:_e0]]
                _le = L_eff_q[_s0:_e0, None]
                e_pois_q[_s0:_e0] = (_pk / (8.0 * _le * _pk + 1.0)).sum(dim=1)
            h_ex_q = (1.0 - bc_bq) - e_pois_q
            z_orth_q = ((h_ex_q - ood_st["h_med_k"][k_bq]) / ood_st["h_mad_k"][k_bq].clamp_min(1e-4)).clamp(min=0.0)
            ood_t = torch.hypot(ood_t, z_orth_q)
        ood_score = ood_t.detach().cpu().numpy().astype(np.float32)
        Z_q_np = Z_q.detach().cpu().numpy().astype(np.float32)

        if is_ad and not is_backed:
            adata_q.obsm["X_meniscus"] = Z_q_np
            adata_q.obs["meniscus_ood_distance"] = ood_score
            return adata_q

        return {
            "Z": Z_q_np,
            "ood_distance": ood_score,
        }

    def _resolve_denoise_inputs(
        self,
        data: Any,
        layer: str | None,
        batch_key: str | None,
        batch_idx: Any | None,
        Z: np.ndarray | None,
        genes: Any | None,
        sample_key: str | None = None,
        sample_idx: Any | None = None,
    ):
        if not self.fitted_:
            raise RuntimeError("Meniscus instance is not fitted yet. Call fit_transform first.")

        from_pbx = is_pbx_source(data)
        data, from_path = _coerce_input(data, layer)
        if _is_anndata(data):
            data, layer = _take_raw(data, layer)
        if _is_anndata(data) and from_path:
            data = _align_query_anndata_genes(data, self.var_names_, getattr(self, "var_ids_", None))
        use_sample = (sample_key is not None) or (sample_idx is not None)
        csr_fp: list | None = None
        if _is_anndata(data):
            X_in = data.layers[layer] if layer is not None else data.X
            X_csr = _backed_to_clean_csr(X_in) if _is_backed_matrix(X_in) else _to_clean_csr(X_in)
            zm = data.obsm["X_meniscus"] if ("X_meniscus" in data.obsm and not from_pbx) else None
            zm_ok = zm is not None and (
                not from_path
                or (getattr(zm, "ndim", -1) == 2 and getattr(zm, "shape", None) == (X_csr.shape[0], int(self.K_star_)))
            )
            if Z is not None:
                Z_use = Z
            elif zm_ok:
                Z_use = zm
            else:                                                              # the cells of the fit, in their order, are known by their counts
                csr_fp = _csr_row_fingerprint(X_csr)
                fit_fp = getattr(self, "_fit_csr_fp_", None)
                fit_clean_fp = getattr(self, "_fit_clean_fp_", None)
                if (fit_fp is not None and csr_fp == fit_fp) or (fit_clean_fp is not None and csr_fp == fit_clean_fp):
                    Z_use = self.Z_ref_.detach().cpu().numpy()
                else:
                    raise KeyError("obsm['X_meniscus'] is missing, and these are not the counts that the model was fitted on, in the same order: pass Z, or an AnnData that fit_transform or transform returned.")
            if use_sample:
                raw_b = _labels(data.obs, sample_key, "sample_key") if (sample_idx is None and sample_key is not None) else sample_idx
            else:
                raw_b = _labels(data.obs, batch_key, "batch_key") if (batch_idx is None and batch_key is not None) else batch_idx
        else:
            X_csr = _backed_to_clean_csr(data) if _is_backed_matrix(data) else _to_clean_csr(data)
            Z_use = self.Z_ref_.detach().cpu().numpy() if Z is None else Z
            raw_b = sample_idx if use_sample else batch_idx

        ref_phi = getattr(self, "phi_s_", self.phi_b_) if use_sample else self.phi_b_
        ref_map = getattr(self, "sample_label_map_", self.batch_label_map_) if use_sample else self.batch_label_map_
        if raw_b is not None:
            raw_arr = np.asarray(raw_b)
            b_np, sub_map = _normalize_batch_idx(raw_arr, X_csr.shape[0], return_map=True)
            if len(ref_phi) == 1 and sub_map is not None and len(sub_map) == 1:
                phi_use = ref_phi.copy()
            elif ref_map is not None and sub_map is not None:
                str_fit_map = {str(k): v for k, v in ref_map.items()}
                phi_arr = np.ones(len(sub_map), dtype=np.float32)
                for lbl, sub_code in sub_map.items():
                    if lbl in ref_map:
                        phi_arr[sub_code] = ref_phi[ref_map[lbl]]
                    elif str(lbl) in str_fit_map:
                        phi_arr[sub_code] = ref_phi[str_fit_map[str(lbl)]]
                    else:
                        raise ValueError(
                            f"denoise() received unseen label {lbl!r}; fitted labels are {list(ref_map.keys())}."
                        )
                phi_use = phi_arr
            else:
                raise ValueError("denoise() received multiple batches for a model fitted on a single batch.")
        else:
            if len(self.phi_b_) > 1 or len(getattr(self, "phi_s_", self.phi_b_)) > 1:
                raise ValueError(
                    "Model was fitted with multiple batches/samples; pass batch_key/batch_idx (or sample_key/sample_idx) explicitly to denoise()."
                )
            b_np = np.zeros(X_csr.shape[0], dtype=np.int64)
            phi_use = self.phi_b_

        if X_csr.shape[1] != self.n_vars_full_:
            raise ValueError(f"Expected {self.n_vars_full_} genes matching fit_transform, got {X_csr.shape[1]}")
        if _is_anndata(data) and self.var_names_ is not None:
            if not np.array_equal(np.asarray(data.var_names, dtype=str), self.var_names_):
                raise ValueError("AnnData var_names do not match fit_transform gene order; align genes first.")

        gene_indices = None
        if genes is not None:
            if isinstance(genes, torch.Tensor):
                g_arr = genes.detach().cpu().numpy()
            else:
                g_dt = getattr(genes, "dtype", None)
                if g_dt is not None and getattr(g_dt, "kind", None) == "b" and not isinstance(g_dt, np.dtype):
                    if bool(genes.isna().any()):
                        raise ValueError("Boolean genes mask must not contain missing values.")
                    g_arr = genes.to_numpy(dtype=bool)
                else:
                    g_arr = np.asarray(genes)
            if g_arr.ndim != 1:
                raise ValueError(f"genes must be 1-D, got {g_arr.ndim}-D.")
            if g_arr.dtype == np.bool_:
                if g_arr.shape[0] != self.n_vars_full_:
                    raise ValueError(f"Boolean genes mask length ({g_arr.shape[0]}) != n_vars ({self.n_vars_full_}).")
                gene_indices = np.flatnonzero(g_arr).astype(np.int64)
            elif g_arr.size == 0:
                gene_indices = np.empty(0, dtype=np.int64)
            elif np.issubdtype(g_arr.dtype, np.integer):
                gene_indices = g_arr.astype(np.int64)
            else:
                if self.var_names_ is None:
                    raise ValueError("String gene names require fitting on an AnnData with var_names.")
                v_map = {g: i for i, g in enumerate(self.var_names_)}
                missing = [str(g) for g in g_arr if str(g) not in v_map]
                if missing:
                    raise KeyError(f"Genes not found in fitted var_names: {missing[:5]}")
                gene_indices = np.array([v_map[str(g)] for g in g_arr], dtype=np.int64)

        return X_csr, np.asarray(Z_use, dtype=np.float32), b_np, phi_use, gene_indices, csr_fp, data

    def _resolve_denoise_ambient_fraction(
        self,
        data: Any,
        X_csr: sp.csr_matrix,
        Z: np.ndarray | None,
        csr_fp: list | None = None,
    ) -> np.ndarray | None:
        """Resolve per-cell ambient fractions safely without positional mismatch on reordered/subset inputs.

        When an explicit ``Z`` is supplied, always returns ``None`` so neighbor weights use effective
        depth ``L_j`` alone. Otherwise, uses ``adata.obs['meniscus_ambient_fraction']`` whenever present
        and finite real-convertible (numeric, numeric string, or numeric Categorical; rejecting bool,
        complex, temporal, or non-numeric columns); otherwise uses fitted ``ambient_fraction_`` only
        when the chunk-invariant row-order fingerprint matches either the fitted raw or cleaned matrix
        exactly, falling back to ``None`` (effective depth ``L_j`` alone).
        """
        if Z is not None:
            return None
        if _is_anndata(data) and "meniscus_ambient_fraction" in data.obs:
            arr = _extract_real_1d_obs(data.obs["meniscus_ambient_fraction"], X_csr.shape[0])
            if arr is not None:
                return arr
        amb_fit = getattr(self, "ambient_fraction_", None)
        fit_fp = getattr(self, "_fit_csr_fp_", None)
        fit_clean_fp = getattr(self, "_fit_clean_fp_", None)
        if amb_fit is not None and (fit_fp is not None or fit_clean_fp is not None) and len(amb_fit) == X_csr.shape[0]:
            cur_fp = csr_fp if csr_fp is not None else _csr_row_fingerprint(X_csr)
            if (fit_fp is not None and cur_fp == fit_fp) or (fit_clean_fp is not None and cur_fp == fit_clean_fp):
                return np.asarray(amb_fit, dtype=np.float64)
            if _is_anndata(data):
                msg_d9 = (
                    "AnnData lacks obs['meniscus_ambient_fraction'] and its row-order fingerprint does not match the fitted matrix while Z is None; "
                    "using obsm['X_meniscus'] with depth-only weighting. Retain obs['meniscus_ambient_fraction'] or pass explicit Z=."
                )
            else:
                msg_d9 = (
                    "Raw matrix row-order fingerprint does not match the fitted matrix while Z is None; "
                    "falling back to depth-only weighting and fit-order Z_ref_. Pass an AnnData object or explicit Z= for reordered inputs."
                )
            warnings.warn(msg_d9, UserWarning, stacklevel=3)
        return None

    def denoise(
        self,
        data: Any,
        layer: str | None = None,
        batch_key: str | None = None,
        batch_idx: Any | None = None,
        sample_key: str | None = None,
        sample_idx: Any | None = None,
        Z: np.ndarray | None = None,
        return_sparse_operator: bool = False,
        genes: Any | None = None,
        chunk_rows: int = 2048,
    ) -> np.ndarray | tuple[sp.csr_matrix, np.ndarray]:
        """Compute 2-source per-gene LOMO reversible co-neighbor denoised expression rates.

        Neighbor weights scale by clean effective molecules ``L_j * (1 - rho_j)`` when ``Z is None``
        and matching ambient fractions are available (via ``adata.obs['meniscus_ambient_fraction']``
        or exact row-order fingerprint match to the fitted matrix). Passing an explicit ``Z`` override
        skips ambient weighting and uses effective depth ``L_j`` alone.

        When ``return_sparse_operator=True``, returns ``(K_loo, L)``: the zero-diagonal leave-self-out reversible
        co-neighbor operator, a sparse matrix for ``N <= 100,000`` and above that the same operator as a
        ``scipy.sparse.linalg.LinearOperator`` that applies its two sparse factors (O(N k) memory).
        """
        X_csr, Z_use, b_np, phi_use, gene_indices, csr_fp, data_coerced = self._resolve_denoise_inputs(
            data, layer, batch_key, batch_idx, Z, genes, sample_key=sample_key, sample_idx=sample_idx
        )
        _lin_sc = getattr(X_csr, "_meniscus_linear_row_scale", None)
        if Z_use.shape[1] == 0:
            # Structureless fit (K_raw == 0): exact rank-1 pool prediction L_i * p_glob_g.
            L_row = np.asarray(X_csr.sum(axis=1), dtype=np.float64).ravel()
            if _lin_sc is not None:
                L_row = L_row * _lin_sc.astype(np.float64)
            p_full = np.zeros(self.n_vars_full_, dtype=np.float64)
            p_full[self.active_genes_] = self.spec_state_["p_glob"].detach().cpu().numpy().astype(np.float64)
            p_sub = p_full[gene_indices] if gene_indices is not None else p_full
            mu_out = (L_row[:, None] * p_sub[None, :]).astype(np.float32)
            if return_sparse_operator:
                N_d = X_csr.shape[0]
                return sp.csr_matrix((N_d, N_d), dtype=np.float32), L_row.astype(np.float32)
            return mu_out
        amb_use = self._resolve_denoise_ambient_fraction(data_coerced, X_csr, Z, csr_fp=csr_fp)
        with thread_budget(self.n_threads), _cuda_deterministic_scope(self.device):
            den_out = denoise_adaptive_manifold_eb(
                X_csr,
                Z_use,
                self.theta_full_,
                b_np,
                self.device,
                phi_b=phi_use,
                return_sparse_operator=return_sparse_operator,
                gene_indices=gene_indices,
                chunk_rows=chunk_rows,
                ambient_fraction=amb_use,
            )
        if _lin_sc is not None:
            if return_sparse_operator:
                K_op, L_op = den_out
                return K_op, (L_op * _lin_sc).astype(np.float32)
            return (den_out * _lin_sc[:, None]).astype(np.float32)
        return den_out

    def denoise_iter(
        self,
        data: Any,
        layer: str | None = None,
        batch_key: str | None = None,
        batch_idx: Any | None = None,
        sample_key: str | None = None,
        sample_idx: Any | None = None,
        Z: np.ndarray | None = None,
        genes: Any | None = None,
        chunk_rows: int = 2048,
        axis: str = "cells",
    ) -> Iterator[tuple[int, int, np.ndarray]]:
        """Stream 2-source LOMO denoised rates with bounded memory by cell slabs (axis='cells') or gene slabs (axis='genes').

        When ``Z is None``, uses ``L_j * (1 - rho_j)`` neighbor weights if matching ambient
        fractions are available via ``adata.obs['meniscus_ambient_fraction']`` or row-order
        fingerprint match; passing an explicit ``Z`` skips ambient weighting (using ``L_j`` alone).
        """
        X_csr, Z_use, b_np, phi_use, gene_indices, csr_fp, data_coerced = self._resolve_denoise_inputs(
            data, layer, batch_key, batch_idx, Z, genes, sample_key=sample_key, sample_idx=sample_idx
        )
        _lin_sc = getattr(X_csr, "_meniscus_linear_row_scale", None)
        if Z_use.shape[1] == 0:
            L_row = np.asarray(X_csr.sum(axis=1), dtype=np.float64).ravel()
            if _lin_sc is not None:
                L_row = L_row * _lin_sc.astype(np.float64)
            p_full = np.zeros(self.n_vars_full_, dtype=np.float64)
            p_full[self.active_genes_] = self.spec_state_["p_glob"].detach().cpu().numpy().astype(np.float64)
            p_sub = p_full[gene_indices] if gene_indices is not None else p_full
            if axis == "genes":
                def _gen_g():
                    G_d = len(p_sub)
                    for g0 in range(0, G_d, max(16, int(chunk_rows))):
                        g1 = min(G_d, g0 + max(16, int(chunk_rows)))
                        yield g0, g1, (L_row[:, None] * p_sub[None, g0:g1]).astype(np.float32)
                return _gen_g()
            def _gen_c():
                N_d = len(L_row)
                for r0 in range(0, N_d, max(1, int(chunk_rows))):
                    r1 = min(N_d, r0 + max(1, int(chunk_rows)))
                    yield r0, r1, (L_row[r0:r1, None] * p_sub[None, :]).astype(np.float32)
            return _gen_c()
        amb_use = self._resolve_denoise_ambient_fraction(data_coerced, X_csr, Z, csr_fp=csr_fp)
        base_it = budgeted(denoise_adaptive_manifold_eb_iter(
            X_csr,
            Z_use,
            self.theta_full_,
            b_np,
            self.device,
            phi_b=phi_use,
            gene_indices=gene_indices,
            chunk_rows=chunk_rows,
            axis=axis,
            ambient_fraction=amb_use,
        ), self.n_threads)
        if _lin_sc is None:
            return base_it
        def _scaled_it():
            for s0, e0, blk in base_it:
                if axis == "genes":
                    yield s0, e0, (blk * _lin_sc[:, None]).astype(np.float32)
                else:
                    yield s0, e0, (blk * _lin_sc[s0:e0, None]).astype(np.float32)
        return _scaled_it()

    def save(self, path: str | pathlib.Path) -> pathlib.Path:
        """Save fitted Meniscus reference state to a portable, device-agnostic .npz archive (no pickle)."""
        arrays = self.to_arrays()
        out_path = pathlib.Path(path)
        if out_path.suffix != ".npz":
            out_path = out_path.with_name(out_path.name + ".npz")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_path, **arrays)
        return out_path

    def to_arrays(self) -> dict[str, np.ndarray | str]:
        """The fitted model as a flat dict of numpy arrays and one JSON string (``meta_json``), as ``save`` writes it.

        It can be kept in ``adata.uns`` and written with the AnnData; ``Meniscus.from_arrays`` makes the model of it again.
        """
        if not self.fitted_:
            raise RuntimeError("Cannot save an unfitted Meniscus model.")

        def _enc_map(m):
            if m is None:
                return None
            return [[k, int(v), isinstance(k, int)] for k, v in m.items()]

        meta = {
            "version": __version__,
            "emb_mode": str(self.spec_state_.get("emb_mode", "asinh_pearson")),
            "seed": int(self.seed),
            "n_vars_full": int(self.n_vars_full_),
            "K_star": int(self.K_star_),
            "K_raw": int(self.K_raw_),
            "has_latent_structure": bool(self.has_latent_structure_),
            "M_lin": int(self.M_lin_),
            "th_med": float(self.spec_state_["th_med"]),
            "L_ref": float(self.spec_state_["L_ref"]),
            "tau_null": float(self.spec_state_.get("tau_null", 0.0)),
            "n_selected_genes": int(self.spec_state_.get("n_selected_genes", 0)),
            "batch_label_map": _enc_map(self.batch_label_map_),
            "sample_label_map": _enc_map(getattr(self, "sample_label_map_", self.batch_label_map_)),
            "batch_key": getattr(self, "batch_key_", None),
            "sample_key": getattr(self, "sample_key_", None),
            "has_var_names": self.var_names_ is not None,
            "has_var_ids": getattr(self, "var_ids_", None) is not None,
            "has_ambient_fraction": getattr(self, "ambient_fraction_", None) is not None,
            "fit_csr_fp": getattr(self, "_fit_csr_fp_", None),
            "fit_clean_fp": getattr(self, "_fit_clean_fp_", None),
        }
        arrays = {
            "V": self.spec_state_["V"].detach().cpu().numpy().astype(np.float32),
            "S": self.spec_state_["S"].detach().cpu().numpy().astype(np.float32),
            "cm_w": self.spec_state_["cm_w"].detach().cpu().numpy().astype(np.float32),
            "w_g": self.spec_state_["w_g"].detach().cpu().numpy().astype(np.float32),
            "p_glob": self.spec_state_["p_glob"].detach().cpu().numpy().astype(np.float32),
            "Z_raw": self.spec_state_["Z"].detach().cpu().numpy().astype(np.float32),
            "Z_ref": self.Z_ref_.detach().cpu().numpy().astype(np.float32),
            "active_genes": self.active_genes_.astype(np.bool_),
            "theta_g": self.theta_g_.detach().cpu().numpy().astype(np.float32),
            "theta_full": self.theta_full_.astype(np.float32),
            "phi_b": self.phi_b_.astype(np.float32),
            "phi_s": getattr(self, "phi_s_", self.phi_b_).astype(np.float32),
            "p_amb": self.p_amb_.detach().cpu().numpy().astype(np.float32),
        }
        if self.var_names_ is not None:
            arrays["var_names"] = np.asarray(self.var_names_, dtype=np.str_)
        if getattr(self, "var_ids_", None) is not None:
            arrays["var_ids"] = np.asarray(self.var_ids_, dtype=np.str_)
        if getattr(self, "ambient_fraction_", None) is not None:
            arrays["ambient_fraction"] = np.asarray(self.ambient_fraction_, dtype=np.float32)
        dm_plan = self.spec_state_.get("dm_plan")
        if dm_plan is not None:
            meta["dm_mode"] = str(dm_plan["mode"])
            meta["dm_law"] = str(dm_plan["law"])
            meta["dm_R"] = float(dm_plan["R"])
            meta["dm_lo"] = float(dm_plan["lo"])
            meta["dm_hi"] = float(dm_plan["hi"])
            meta["dm_n_nodes"] = int(dm_plan["n_nodes"])
            for k_dm in ("m", "v", "W_cheb", "B_cheb", "H_mean", "mu_w", "w_e", "B_w"):
                arrays[f"dm_{k_dm}"] = dm_plan[k_dm].detach().cpu().numpy().astype(np.float64)
            for idx_a, a_t in enumerate(dm_plan["A"]):
                arrays[f"dm_A{idx_a}"] = a_t.detach().cpu().numpy().astype(np.float64)
        fl_st = self.spec_state_.get("flow_state")
        if fl_st is not None:
            for k_fl in ("m_u", "b_u", "rate", "U"):
                arrays[f"flow_{k_fl}"] = fl_st[k_fl].detach().cpu().numpy().astype(np.float64)
        align_st = getattr(self, "align_state_", None)
        if align_st is not None:
            meta["align_sigma"] = float(align_st["sigma"])
            meta["align_M_al"] = int(align_st["M_al"])
            meta["align_scale_1d"] = float(align_st.get("scale_1d", 1.0))
            for k_al in ("Y_blk", "beta_bm", "beta_bar_b", "div_pen"):
                arrays[f"align_{k_al}"] = align_st[k_al].detach().cpu().numpy().astype(np.float32)
        for attr_name, key_pfx in (("_ivf_z_ref_", "ivf_z"), ("_ivf_raw_ref_", "ivf_raw")):
            idx_obj = getattr(self, attr_name, None)
            if idx_obj is not None:
                arrays[f"{key_pfx}_centroids"] = idx_obj["centroids"].detach().cpu().numpy().astype(np.float32)
                arrays[f"{key_pfx}_ref_ord"] = idx_obj["ref_ord"].detach().cpu().numpy().astype(np.int64)
                arrays[f"{key_pfx}_list_starts"] = np.asarray(idx_obj["list_starts"], dtype=np.int64)
        ood_st = getattr(self, "_ood_ref_state_", None)
        if ood_st is not None:
            for k_o, v_o in ood_st.items():
                arrays[f"ood_{k_o}"] = v_o.detach().cpu().numpy().astype(np.float32)
        return arrays | {"meta_json": json.dumps(meta)}

    @classmethod
    def load(cls, path: str | pathlib.Path, device: str | torch.device = "auto") -> "Meniscus":
        """Load a saved Meniscus reference model onto any CPU or CUDA device (zero pickle)."""
        in_path = pathlib.Path(path)
        if not in_path.exists():
            named = (in_path.with_name(in_path.name + ".npz"), in_path.with_suffix(".npz"))          # as ``save`` names it, and as it did before 0.24
            in_path = next((p for p in named if p.exists()), in_path)
        with np.load(in_path, allow_pickle=False) as data:
            return cls.from_arrays(data, device=device)

    @classmethod
    def from_arrays(cls, data: Mapping, device: str | torch.device = "auto") -> "Meniscus":
        """The model that ``to_arrays`` was called on, on any device."""
        meta = json.loads(str(np.asarray(data["meta_json"]).item()))
        m = cls(device=device, seed=int(meta["seed"]))
        dev = m.device

        def _dec_map(raw):
            if raw is None:
                return None
            return {(int(k) if is_int else str(k)): int(v) for k, v, is_int in raw}

        if "p_glob" not in data:
            raise ValueError("Incompatible pre-v0.8.0 Meniscus checkpoint (missing p_glob); refit with v0.8.0+.")
        m.batch_key_ = meta.get("batch_key")
        m.sample_key_ = meta.get("sample_key")
        m.spec_state_ = {
            "V": torch.as_tensor(data["V"], dtype=torch.float32, device=dev),
            "S": torch.as_tensor(data["S"], dtype=torch.float32, device=dev),
            "cm_w": torch.as_tensor(data["cm_w"], dtype=torch.float32, device=dev),
            "w_g": torch.as_tensor(data["w_g"], dtype=torch.float32, device=dev),
            "p_glob": torch.as_tensor(data["p_glob"], dtype=torch.float32, device=dev),
            "Z": torch.as_tensor(data["Z_raw"], dtype=torch.float32, device=dev),
            "th_med": float(meta["th_med"]),
            "L_ref": float(meta["L_ref"]),
            "K_star": int(meta["K_star"]),
            "K_raw": int(meta["K_raw"]),
            "tau_null": float(meta.get("tau_null", 0.0)),
            "n_selected_genes": int(meta.get("n_selected_genes", 0)),
            "emb_mode": str(meta.get("emb_mode", "asinh_pearson")),
        }
        if meta.get("emb_mode") == "rate_log1p" and "dm_mode" in meta and "dm_m" in data:
            m.spec_state_["dm_plan"] = {
                "mode": str(meta["dm_mode"]),
                "law": str(meta.get("dm_law", "gamma_poisson")),           # not written before 0.23
                "R": float(meta["dm_R"]),
                "lo": float(meta["dm_lo"]),
                "hi": float(meta["dm_hi"]),
                "n_nodes": int(meta["dm_n_nodes"]),
                "m": torch.as_tensor(data["dm_m"], dtype=torch.float64, device=dev),
                "v": torch.as_tensor(data["dm_v"], dtype=torch.float64, device=dev),
                "A": tuple(torch.as_tensor(data[f"dm_A{i}"], dtype=torch.float64, device=dev) for i in range(3)),
                "W_cheb": torch.as_tensor(data["dm_W_cheb"], dtype=torch.float64, device=dev),
                "B_cheb": torch.as_tensor(data["dm_B_cheb"], dtype=torch.float64, device=dev),
                "H_mean": torch.as_tensor(data["dm_H_mean"], dtype=torch.float64, device=dev),
                "mu_w": torch.as_tensor(data["dm_mu_w"], dtype=torch.float64, device=dev),
                "w_e": torch.as_tensor(data["dm_w_e"], dtype=torch.float64, device=dev),
                "B_w": torch.as_tensor(data["dm_B_w"], dtype=torch.float64, device=dev),
            }
            if "flow_U" in data:
                m.spec_state_["flow_state"] = {
                    "m_u": torch.as_tensor(data["flow_m_u"], dtype=torch.float64, device=dev),
                    "b_u": torch.as_tensor(data["flow_b_u"], dtype=torch.float64, device=dev),
                    "rate": torch.as_tensor(data["flow_rate"], dtype=torch.float64, device=dev),
                    "U": torch.as_tensor(data["flow_U"], dtype=torch.float64, device=dev),
                    "R": float(meta["dm_R"]),
                }
        m.Z_ref_ = torch.as_tensor(data["Z_ref"], dtype=torch.float32, device=dev)
        m.active_genes_ = np.asarray(data["active_genes"], dtype=bool)
        m.n_vars_full_ = int(meta["n_vars_full"])
        m.var_names_ = np.asarray(data["var_names"], dtype=str) if meta.get("has_var_names") else None
        m.var_ids_ = np.asarray(data["var_ids"], dtype=str) if ("var_ids" in data) else None
        m.theta_g_ = torch.as_tensor(data["theta_g"], dtype=torch.float32, device=dev)
        m.theta_full_ = np.asarray(data["theta_full"], dtype=np.float32)
        m.ambient_fraction_ = np.asarray(data["ambient_fraction"], dtype=np.float32) if "ambient_fraction" in data else None
        m._fit_csr_fp_ = meta.get("fit_csr_fp")
        m._fit_clean_fp_ = meta.get("fit_clean_fp")
        m.phi_b_ = np.asarray(data["phi_b"], dtype=np.float32)
        m.phi_s_ = np.asarray(data["phi_s"], dtype=np.float32)
        m.p_amb_ = torch.as_tensor(data["p_amb"], dtype=torch.float32, device=dev)
        m.K_star_ = int(meta["K_star"])
        m.K_raw_ = int(meta["K_raw"])
        m.has_latent_structure_ = bool(meta.get("has_latent_structure", m.K_star_ > 0))
        m.M_lin_ = int(meta["M_lin"])
        m.batch_label_map_ = _dec_map(meta.get("batch_label_map"))
        m.sample_label_map_ = _dec_map(meta.get("sample_label_map"))
        # Derived state: existing checkpoint files need no new fields.
        if "ood_d_ref_local" in data:
            m._ood_ref_state_ = {
                k_o: torch.as_tensor(data[f"ood_{k_o}"], dtype=torch.float32, device=dev)
                for k_o in ("d_ref_local", "d_raw_ref_local", "P_ref_k", "h_med_k", "h_mad_k")
                if f"ood_{k_o}" in data
            }
        else:
            m._ood_ref_state_ = None
        m._ivf_z_ref_ = None
        m._ivf_raw_ref_ = None
        with_cell = m._reference_cells()
        for attr_name, key_pfx, ref_t in (
            ("_ivf_z_ref_", "ivf_z", m.Z_ref_),
            ("_ivf_raw_ref_", "ivf_raw", m.spec_state_["Z"]),
        ):
            if f"{key_pfx}_centroids" in data:
                ro = torch.as_tensor(data[f"{key_pfx}_ref_ord"], dtype=torch.long, device=dev)
                ref_t = ref_t if with_cell is None else ref_t[with_cell]
                setattr(m, attr_name, {
                    "centroids": torch.as_tensor(data[f"{key_pfx}_centroids"], dtype=torch.float32, device=dev),
                    "ref_ord": ro,
                    "X_ref_ord": ref_t[ro],
                    "list_starts": np.asarray(data[f"{key_pfx}_list_starts"], dtype=np.int64),
                })
        if "align_Y_blk" in data and "align_beta_bm" in data:
            m.align_state_ = {
                "Y_blk": torch.as_tensor(data["align_Y_blk"], dtype=torch.float32, device=dev),
                "beta_bm": torch.as_tensor(data["align_beta_bm"], dtype=torch.float32, device=dev),
                "beta_bar_b": torch.as_tensor(data["align_beta_bar_b"], dtype=torch.float32, device=dev),
                "div_pen": torch.as_tensor(data["align_div_pen"], dtype=torch.float32, device=dev),
                "sigma": float(meta.get("align_sigma", 0.1)),
                "M_al": int(meta.get("align_M_al", int(data["align_Y_blk"].shape[0]))),
                "scale_1d": float(meta.get("align_scale_1d", 1.0)),
            }
        else:
            m.align_state_ = None
        m._query_response_ = None
        m.fitted_ = True
        return m


def embed(data: Any, batch: Any | None = None, sample_key: Any | None = None, layer: str | None = None, device: str | torch.device = "auto", seed: int = 0) -> np.ndarray:
    """Embedding of raw counts, float32 [cells, components]: ``Meniscus(device, seed).fit_embed(...)``."""
    return Meniscus(device=device, seed=seed).fit_embed(data, batch=batch, sample_key=sample_key, layer=layer)
