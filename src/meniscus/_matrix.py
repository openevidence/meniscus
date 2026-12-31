"""Row-block streamed sparse matrix abstraction, contiguous group ordering, and 2^24-safe primitives."""
from __future__ import annotations

import ctypes
import sys
from typing import Iterator

import numpy as np
import scipy.sparse as sp
import torch


def safe_quantile(x: torch.Tensor, q: float, max_exact: int = 16_000_000) -> float:
    """Compute quantile safely even when x.numel() exceeds PyTorch's 2^24 quantile limit."""
    n = x.numel()
    if n == 0:
        return 0.0
    flat = x.reshape(-1)
    if n <= max_exact:
        return float(torch.quantile(flat.float(), q).item())
    # Deterministic strided order-statistic subsample of ~2M points (SE < 1e-4 on continuous quantiles)
    step = max(1, n // 2_000_000)
    sub = flat[::step].float()
    return float(torch.quantile(sub, q).item())


def safe_multinomial(probs: torch.Tensor, num_samples: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """Deterministic categorical sampling with replacement (avoids CUDA multinomial & cumsum non-determinism)."""
    n = probs.numel()
    if num_samples < 0:
        raise ValueError(f"num_samples must be non-negative, got {num_samples}")
    if num_samples == 0:
        return torch.empty((0,), dtype=torch.long, device=probs.device)
    if n == 0:
        raise ValueError("Cannot sample from an empty probability tensor.")
    p_raw = probs.detach().to("cpu", dtype=torch.float64).reshape(-1).numpy()
    if not np.all(np.isfinite(p_raw)) or float(p_raw.min()) < 0.0:
        raise ValueError("safe_multinomial expects finite non-negative probabilities.")
    cdf_np = np.cumsum(p_raw, dtype=np.float64)
    tot = float(cdf_np[-1])
    if tot <= 1e-12:
        cdf_np = np.linspace(1.0 / float(n), 1.0, n, dtype=np.float64)
    else:
        cdf_np /= tot
        cdf_np[-1] = 1.0
    cdf = torch.from_numpy(cdf_np).to(device=probs.device, dtype=torch.float64)
    u = torch.rand((num_samples,), dtype=torch.float64, device=probs.device, generator=generator)
    return torch.searchsorted(cdf, u, right=True).clamp(0, n - 1).long()


def build_group_order(group_idx: np.ndarray, n_groups: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stable permutation grouping cells contiguously by group_idx in O(N).

    Returns (order, inv_order, group_starts) where cells of group g occupy
    positions [group_starts[g], group_starts[g + 1]) in the grouped order.
    """
    order = np.argsort(group_idx, kind="stable").astype(np.int64)
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order), dtype=np.int64)
    counts = np.bincount(group_idx, minlength=n_groups).astype(np.int64)
    starts = np.zeros(n_groups + 1, dtype=np.int64)
    starts[1:] = np.cumsum(counts)
    return order, inv_order, starts


def validate_sparse_data(data: np.ndarray) -> None:
    """Validate finite non-negative count entries."""
    if data.size == 0:
        return
    if not np.all(np.isfinite(data)):
        raise ValueError("Input count matrix contains NaN or infinite values.")
    if float(data.min()) < 0.0:
        raise ValueError("Input count matrix contains negative values; raw non-negative counts are required.")


def release_memory(device: torch.device, above: int = 4 << 30) -> None:
    """Give graphics memory back that no tensor uses any more, if so much is held (4 GB) that others may lack it."""
    if device.type == "cuda" and torch.cuda.memory_reserved(device) > above:
        torch.cuda.empty_cache()


def return_freed_pages() -> None:
    """Give the system back what this process has freed: glibc keeps the pages of many small arrays, and what is made next lies on top."""
    trim = getattr(ctypes.CDLL(None), "malloc_trim", None) if sys.platform == "linux" else None
    if trim is not None:
        trim(0)


class CompactCSR:
    """Counts by row in three bytes each: whole numbers, their columns as uint16 and themselves as uint8.

    Nothing is rounded: counts of 255 and more have the mark 255, and are kept apart as float32 with where they belong.
    (More than 65,536 columns take int32, and six bytes.)  One billion counts need 2.8 GB instead of 7.5.
    """

    MARK = 255
    WINDOW = 4_000_000                       # counts read or converted at once

    def __init__(self, shape: tuple[int, int], indptr: np.ndarray, indices: np.ndarray, small: np.ndarray, large_at: np.ndarray, large: np.ndarray):
        self.shape = (int(shape[0]), int(shape[1]))
        self.indptr, self.indices, self.small, self.large_at, self.large = indptr, indices, small, large_at, large
        self.nnz = int(indptr[-1])
        self.dtype = np.dtype(np.float32)

    @classmethod
    def from_h5_group(cls, group, order: np.ndarray | None = None) -> "CompactCSR | None":
        """The sparse matrix (CSR or CSC) of an AnnData file, read once from front to back; ``order``: rows of the file in the order in which they are kept.

        None unless it holds whole numbers, not all of them 1, each place once: anything else is for the usual reader.
        """
        kind = group.attrs.get("encoding-type", "")
        if kind not in ("csr_matrix", "csc_matrix"):
            return None
        n, genes = (int(v) for v in group.attrs["shape"])
        data, minor, start = group["data"], group["indices"], np.asarray(group["indptr"][:], dtype=np.int64)
        nnz, by_row = int(data.shape[0]), kind == "csr_matrix"
        if len(start) != (n if by_row else genes) + 1 or not len(minor) == nnz == start[-1]:
            return None
        to = np.arange(n, dtype=np.int64)                                      # where every row of the file goes
        if order is not None:
            to[order] = np.arange(n, dtype=np.int64)
        length = np.zeros(n, dtype=np.int64)
        if by_row:
            length[to] = np.diff(start)
        else:
            for a in range(0, nnz, cls.WINDOW):
                length += np.bincount(to[minor[a:a + cls.WINDOW]], minlength=n)
        indptr = np.concatenate([[0], np.cumsum(length)])
        free = indptr[:-1].copy()                                              # next place in every row
        indices = np.empty(nnz, dtype=np.uint16 if genes <= 1 << 16 else np.int32)
        small, at, large, ones = np.empty(nnz, dtype=np.uint8), [], [], True
        first = 0
        while first < len(start) - 1:                                          # whole rows, or whole columns
            last = max(first + 1, int(np.searchsorted(start, start[first] + cls.WINDOW, side="right")) - 1)
            part = slice(int(start[first]), int(start[last]))
            x, size, major = np.asarray(data[part], dtype=np.float32), np.diff(start[first:last + 1]), np.arange(first, last)
            first = last
            if not x.size:
                continue
            validate_sparse_data(x)
            if x.min() <= 0 or np.any(x != np.rint(x)):
                return None
            ones &= x.max() == 1
            if by_row:
                column, begin = minor[part], indptr[to[major]]
                place = np.arange(x.size) + np.repeat(begin - (start[major] - part.start), size)
            else:
                row = to[minor[part]]
                by = np.argsort(row, kind="stable")                            # columns stay in their order
                x, column = x[by], np.repeat(major, size)[by]
                count = np.bincount(row, minlength=n)
                some = np.flatnonzero(count)
                place = np.arange(x.size) + np.repeat(free[some] - (np.cumsum(count[some]) - count[some]), count[some])
                free += count
            indices[place] = column
            small[place] = np.minimum(x, cls.MARK).astype(np.uint8)
            big = x >= cls.MARK
            at.append(place[big]), large.append(x[big])
        if ones:
            return None
        at, large = (np.concatenate(v) if v else np.empty(0) for v in (at, large))
        by = np.argsort(at)
        out = cls((n, genes), indptr, indices, small, at[by].astype(np.int64), large[by].astype(np.float32))
        return out if out._sorted() else None

    def tiles(self):
        """Tiles of rows (first, last) with about ``WINDOW`` counts."""
        first = 0
        while first < self.shape[0]:
            last = max(first + 1, int(np.searchsorted(self.indptr, self.indptr[first] + self.WINDOW, side="right")) - 1)
            yield first, min(last, self.shape[0])
            first = last

    def _sorted(self) -> bool:
        """Put the columns of every row in order; False if one is there twice."""
        for a, b in self.tiles():
            part = slice(int(self.indptr[a]), int(self.indptr[b]))
            key = np.repeat(np.arange(b - a, dtype=np.int64), np.diff(self.indptr[a:b + 1])) * self.shape[1] + self.indices[part]
            rising = np.diff(key) > 0
            if rising.all():
                continue
            x, by = self._values(part), np.argsort(key, kind="stable")
            if np.any(np.diff(key[by]) == 0):
                return False
            self.indices[part], self.small[part], x = self.indices[part][by], self.small[part][by], x[by]
            low, high = np.searchsorted(self.large_at, (part.start, part.stop))
            self.large_at[low:high] = part.start + np.flatnonzero(x >= self.MARK)
            self.large[low:high] = x[x >= self.MARK]
        return True

    def _values(self, part: slice) -> np.ndarray:
        x = self.small[part].astype(np.float32)
        low, high = np.searchsorted(self.large_at, (part.start, part.stop))
        x[self.large_at[low:high] - part.start] = self.large[low:high]
        return x

    def rows(self, ids: np.ndarray | slice, columns: np.ndarray | None = None, n_columns: int | None = None) -> sp.csr_matrix:
        """Rows as a float32 CSR matrix, with the ``columns`` renumbered (-1: left out) if given."""
        if isinstance(ids, slice):
            part = slice(int(self.indptr[ids.start]), int(self.indptr[ids.stop]))
            length, column, x = np.diff(self.indptr[ids.start:ids.stop + 1]), self.indices[part].astype(np.int32), self._values(part)
        else:
            length = self.indptr[ids + 1] - self.indptr[ids]
            place = np.arange(length.sum()) + np.repeat(self.indptr[ids] - (np.cumsum(length) - length), length)
            column, x = self.indices[place].astype(np.int32), self.small[place].astype(np.float32)
            big = np.flatnonzero(self.small[place] == self.MARK)
            x[big] = self.large[np.searchsorted(self.large_at, place[big])]
        if columns is not None:
            column = columns[column]
            keep = column >= 0
            if not keep.all():
                row = np.repeat(np.arange(len(length)), length)[keep]
                length, column, x = np.bincount(row, minlength=len(length)), column[keep], x[keep]
        start = np.concatenate([[0], np.cumsum(length)]).astype(np.int32 if len(x) < 1 << 31 else np.int64)
        return sp.csr_matrix((x, column, start), shape=(len(length), n_columns or self.shape[1]), copy=False)

    def tocsr(self) -> sp.csr_matrix:
        return self.rows(slice(0, self.shape[0]))

    def on_device(self, first: int, last: int, device: torch.device, columns: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Rows as (row, column, value) on a graphics card, which unpacks them itself."""
        part = slice(int(self.indptr[first]), int(self.indptr[last]))
        length = torch.as_tensor(np.diff(self.indptr[first:last + 1]), device=device)
        row = torch.repeat_interleave(torch.arange(last - first, dtype=torch.int32, device=device), length, output_size=part.stop - part.start)
        column = self.indices[part]
        column = torch.as_tensor(column.view(np.int16), device=device).to(torch.int32) & 0xFFFF if column.dtype == np.uint16 else torch.as_tensor(column, device=device)
        x = torch.as_tensor(self.small[part], device=device).float()
        low, high = np.searchsorted(self.large_at, (part.start, part.stop))
        if high > low:
            x[torch.as_tensor(self.large_at[low:high] - part.start, device=device)] = torch.as_tensor(self.large[low:high], device=device)
        if columns is None:
            return row, column, x
        column = columns[column.long()]
        keep = column >= 0
        return (row, column, x) if bool(keep.all()) else (row[keep], column[keep], x[keep])


class RowBlockMatrix:
    """Row-block streamed sparse matrix supporting in-memory CSR and backed AnnData/HDF5.

    Guarantees every yielded device shard has strictly < max_nnz (< 2^31) nonzeros,
    eliminating int32 CSR pointer overflow and bounding GPU VRAM to O(max_nnz) (~2-6 GB)
    regardless of total dataset size (10k to 100M+ droplets).
    For small/medium matrices (total nnz <= max_nnz), the single shard is cached on device
    for zero re-transfer overhead.
    """

    def __init__(
        self,
        source,
        device: torch.device,
        active_genes: np.ndarray | None = None,
        row_order: np.ndarray | None = None,
        max_block_nnz: int | None = None,
        read_chunk_rows: int = 32_768,
    ):
        self.device = device
        self.max_block_nnz = int(max_block_nnz or 60_000_000)
        self.scratch = 48 * self.max_block_nnz                                 # bytes that may be held besides the counts, whatever the size of the pieces below
        self.read_chunk_rows = int(read_chunk_rows)
        self.active_genes = active_genes
        if row_order is not None:
            ro_arr = np.asarray(row_order)
            if ro_arr.dtype == np.bool_:
                raise ValueError("row_order must contain integer row indices, not a boolean mask.")
            self.row_order = ro_arr.astype(np.int64, copy=False)
        else:
            self.row_order = None

        self._is_compact = isinstance(source, CompactCSR)
        self._is_csr = sp.isspmatrix_csr(source) or self._is_compact
        self._source = source
        self.n_obs = int(len(self.row_order)) if self.row_order is not None else int(source.shape[0])
        if active_genes is not None:
            self._act_idx = np.flatnonzero(active_genes).astype(np.int64)
            self.n_vars = int(self._act_idx.size)
            self._col_map = np.full(int(source.shape[1]), -1, dtype=np.int32)
            self._col_map[self._act_idx] = np.arange(self.n_vars, dtype=np.int32)
            self._all_active = bool(self.n_vars == int(source.shape[1]))
        else:
            self._act_idx = None
            self._col_map = None
            self.n_vars = int(source.shape[1])
            self._all_active = True
        self._col_map_dev = (
            torch.as_tensor(self._col_map, dtype=torch.int32, device=self.device)
            if self._is_compact and not self._all_active and self.device.type == "cuda"
            else None
        )

        # Precompute per-row nnz and block boundaries when CSR is in memory
        self._cached_single: tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._held_sample: tuple[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None
        self._packed: tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._packed_enabled: bool = False
        self._row_cut: np.ndarray | None = None
        if self._is_csr:
            self._indptr = source.indptr
            self._indices = None if self._is_compact else source.indices
            self._data = None if self._is_compact else source.data
            if self.row_order is not None:
                row_nnz = np.diff(self._indptr)[self.row_order]
            else:
                row_nnz = np.diff(self._indptr)
            self.total_nnz = int(row_nnz.sum())
            self._row_nnz = row_nnz
            if max_block_nnz is None and self.device.type == "cuda":           # the more there is besides, the smaller the pieces that share the card with it
                self.max_block_nnz = 7_500_000 if self.total_nnz > 120_000_000 else 15_000_000 if self.total_nnz > 30_000_000 else 60_000_000
            # Precompute exact shard boundaries each with <= max_block_nnz nonzeros
            self._row_cs = np.zeros(self.n_obs + 1, dtype=np.int64)
            self._row_cs[1:] = np.cumsum(row_nnz, dtype=np.int64)
            self._blocks: list[tuple[int, int]] = []
            s0 = 0
            while s0 < self.n_obs:
                e0 = int(np.searchsorted(self._row_cs, self._row_cs[s0] + self.max_block_nnz, side="right")) - 1
                if e0 <= s0:
                    e0 = s0 + 1
                self._blocks.append((s0, min(self.n_obs, e0)))
                s0 = min(self.n_obs, e0)
            if len(self._blocks) == 0:
                self._blocks = [(0, 0)]
            if (
                self.device.type == "cuda"
                and self.n_obs > 0
                and 0 <= self.total_nnz < (1 << 31)
                and len(self._blocks) >= 2
            ):
                scratch = self.scratch
                reclaim = torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
                free_mem = torch.cuda.mem_get_info(self.device)[0] + reclaim
                need_bytes = 8 * (self.total_nnz + self.n_obs + 1)
                if need_bytes <= min(max(scratch // 2, free_mem // 16), free_mem - scratch):
                    self._row_cut = np.r_[0, np.cumsum(self._row_nnz, dtype=np.int64)]
                    self._packed_enabled = True
                    self._load_packed()
        else:
            # Backed HDF5 / AnnData dataset: stream fixed row chunks
            self.total_nnz = -1
            self._blocks = [(s0, min(self.n_obs, s0 + self.read_chunk_rows)) for s0 in range(0, self.n_obs, self.read_chunk_rows)]
            if len(self._blocks) == 0:
                self._blocks = [(0, 0)]

    def _extract_row_slice_csr(self, r0: int, r1: int) -> sp.csr_matrix:
        """Extract [r0:r1) in (ordered) row space as clean float32 CSR with active genes (zero-copy fast path)."""
        if r1 <= r0:
            return sp.csr_matrix((0, self.n_vars), dtype=np.float32)
        if self._is_compact:
            return self._source.rows(slice(r0, r1) if self.row_order is None else self.row_order[r0:r1], None if self._all_active else self._col_map, self.n_vars)
        if self._is_csr:
            if self.row_order is None and self._all_active and self._data.dtype == np.float32 and self._source.has_canonical_format:
                p0 = int(self._indptr[r0])
                p1 = int(self._indptr[r1])
                indptr = (self._indptr[r0 : r1 + 1] - p0).astype(np.int64 if (p1 - p0) >= (1 << 31) else np.int32)
                return sp.csr_matrix((self._data[p0:p1], self._indices[p0:p1], indptr), shape=(r1 - r0, self.n_vars), copy=False)
            if self.row_order is None:
                sub = self._source[r0:r1]
            else:
                sub = self._source[self.row_order[r0:r1]]
            if not sp.isspmatrix_csr(sub):
                sub = sub.tocsr()
            if not self._all_active:
                sub = sub[:, self._act_idx].tocsr()
            if sub.dtype != np.float32:
                sub = sub.astype(np.float32)
            if not sub.has_canonical_format:
                sub.sum_duplicates()
            return sub
        # Backed HDF5 / AnnData matrix slice
        if self.row_order is None:
            raw = self._source[r0:r1]
        else:
            idx = self.row_order[r0:r1]
            # HDF5 fancy indexing requires sorted indices; sort locally and unsort
            loc_ord = np.argsort(idx)
            raw_s = self._source[idx[loc_ord]]
            raw = sp.csr_matrix(raw_s) if not sp.issparse(raw_s) else raw_s.tocsr()
            inv_l = np.empty_like(loc_ord)
            inv_l[loc_ord] = np.arange(len(loc_ord))
            raw = raw[inv_l].tocsr()
        if not sp.issparse(raw):
            arr = np.asarray(raw, dtype=np.float32)
            validate_sparse_data(arr)
            sub = sp.csr_matrix(arr)
        else:
            sub = raw.tocsr().astype(np.float32, copy=False)
            sub.sum_duplicates()
            validate_sparse_data(sub.data)
        if not self._all_active:
            sub = sub[:, self._act_idx].tocsr()
        sub.eliminate_zeros()
        return sub

    def _csr_to_device_coo(self, sub: sp.csr_matrix) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if sub.nnz == 0:
            return (
                torch.empty(0, dtype=torch.int32, device=self.device),
                torch.empty(0, dtype=torch.int32, device=self.device),
                torch.empty(0, dtype=torch.float32, device=self.device),
            )
        counts = np.diff(sub.indptr).astype(np.int64)
        cols = np.asarray(sub.indices, dtype=np.int32)
        vals = np.asarray(sub.data, dtype=np.float32)
        if self.device.type == "cuda":
            # Expand row indices on GPU from compact indptr counts (eliminates CPU np.repeat & 1/3 PCIe H2D)
            cnt_t = torch.as_tensor(counts, dtype=torch.int64, device=self.device)
            rows_t = torch.repeat_interleave(
                torch.arange(sub.shape[0], dtype=torch.int32, device=self.device),
                cnt_t,
                output_size=int(sub.nnz),
            )
            return (
                rows_t,
                torch.as_tensor(cols, dtype=torch.int32, device=self.device),
                torch.as_tensor(vals, dtype=torch.float32, device=self.device),
            )
        rows = np.repeat(np.arange(sub.shape[0], dtype=np.int32), counts)
        return (
            torch.as_tensor(rows, dtype=torch.int32, device=self.device),
            torch.as_tensor(cols, dtype=torch.int32, device=self.device),
            torch.as_tensor(vals, dtype=torch.float32, device=self.device),
        )

    def _device_coo(self, r0: int, r1: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._is_compact and self.row_order is None and self.device.type == "cuda":
            return self._source.on_device(r0, r1, self.device, self._col_map_dev)
        return self._csr_to_device_coo(self._extract_row_slice_csr(r0, r1))

    def _load_packed(self) -> None:
        """Load ordered active-gene CSR once onto CUDA as compact (ptr_i64, col_i32, val_f32)."""
        if self._packed is not None or not self._packed_enabled:
            return
        dev = self.device
        n = self.n_obs
        size = max(self.total_nnz, 0)
        ptr = np.zeros(n + 1, dtype=np.int64)
        col_t = torch.empty(size, device=dev, dtype=torch.int32)
        val_t = torch.empty(size, device=dev, dtype=torch.float32)
        for r0, r1 in self._blocks:
            if r1 <= r0:
                continue
            sub = self._extract_row_slice_csr(r0, r1)
            p = int(ptr[r0])
            end = p + int(sub.nnz)
            ptr[r0 + 1 : r1 + 1] = sub.indptr[1:].astype(np.int64) + p
            if sub.nnz > 0:
                col_t[p:end].copy_(torch.as_tensor(sub.indices, dtype=torch.int32))
                val_t[p:end].copy_(torch.as_tensor(sub.data, dtype=torch.float32))
            del sub
        nnz_act = int(ptr[-1])
        ptr_t = torch.as_tensor(ptr, dtype=torch.long, device=dev)
        self._packed = (ptr, ptr_t, col_t[:nnz_act], val_t[:nnz_act])

    def _packed_slice(self, r0: int, r1: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._load_packed()
        assert self._packed is not None
        ptr, ptr_t, col_t, val_t = self._packed
        p0, p1 = int(ptr[r0]), int(ptr[r1])
        return ptr_t[r0 : r1 + 1] - p0, col_t[p0:p1], val_t[p0:p1]

    def _packed_coo(self, r0: int, r1: int) -> tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]:
        indptr, col_t, val_t = self._packed_slice(r0, r1)
        if col_t.numel() == 0:
            row_t = torch.empty(0, dtype=torch.int32, device=self.device)
        else:
            row_t = torch.repeat_interleave(
                torch.arange(r1 - r0, dtype=torch.int32, device=self.device),
                indptr[1:] - indptr[:-1],
                output_size=int(col_t.numel()),
            )
        return r0, r1, row_t, col_t, val_t

    def sample_csr_device(self, start: int, end: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Return zero-copy device CSR (indptr_i64, col_i32, val_f32) for [start:end) if they fit on the graphics card, else None."""
        if end <= start or self.n_obs <= 0:
            return (
                torch.zeros(max(end - start, 0) + 1, dtype=torch.long, device=self.device),
                torch.empty(0, dtype=torch.int32, device=self.device),
                torch.empty(0, dtype=torch.float32, device=self.device),
            )
        if self._packed_enabled:
            p, x, v = self._packed_slice(start, end)
            if v.numel() > 0:
                ok = v != 0
                if not bool(ok.all().item()):
                    pref = torch.empty(int(v.numel()) + 1, device=v.device, dtype=torch.long)
                    pref[0] = 0
                    torch.cumsum(ok.to(torch.long), dim=0, out=pref[1:])
                    p = pref[p]
                    x = x[ok]
                    v = v[ok]
            return p, x, v
        if len(self._blocks) == 1 and 0 <= self.total_nnz < (1 << 31):
            if self._cached_single is None:
                for _ in self.iter_blocks():
                    pass
            if self._cached_single is None:
                return (
                    torch.zeros(end - start + 1, dtype=torch.long, device=self.device),
                    torch.empty(0, dtype=torch.int32, device=self.device),
                    torch.empty(0, dtype=torch.float32, device=self.device),
                )
            _, _, rl, cl, vl = self._cached_single
            if rl.numel() == 0:
                return (
                    torch.zeros(end - start + 1, dtype=torch.long, device=self.device),
                    torch.empty(0, dtype=torch.int32, device=self.device),
                    torch.empty(0, dtype=torch.float32, device=self.device),
                )
            p0 = int(torch.searchsorted(rl, start, side="left").item())
            p1 = int(torch.searchsorted(rl, end, side="left").item())
            r_sub = rl[p0:p1] - int(start)
            c_sub = cl[p0:p1]
            v_sub = vl[p0:p1]
            if v_sub.numel() > 0:
                ok = v_sub != 0
                if not bool(ok.all().item()):
                    r_sub = r_sub[ok]
                    c_sub = c_sub[ok]
                    v_sub = v_sub[ok]
            indptr = torch.searchsorted(r_sub, torch.arange(end - start + 1, device=self.device, dtype=r_sub.dtype)).long()
            return indptr, c_sub, v_sub
        if self._held_sample is not None and self._held_sample[0] == (start, end):
            return self._held_sample[1]
        self._held_sample = None
        if self.total_nnz < 0 or 8 * int(self._row_cs[end] - self._row_cs[start]) > self.scratch:
            return None
        # One sample at a time is held, as its rows are asked for again and again.
        size, cols, values = [], [], []
        for a, b, row, col, val in self.iter_row_range(start, end):
            some = val != 0
            size.append(torch.bincount(row[some], minlength=b - a))
            cols.append(col[some])
            values.append(val[some])
        self._held_sample = (start, end), (torch.cat((torch.zeros(1, dtype=torch.long, device=self.device), torch.cat(size).cumsum(0))), torch.cat(cols), torch.cat(values))
        return self._held_sample[1]

    def iter_blocks(self) -> Iterator[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Yield (r0, r1, row_loc_i32, col_i32, val_f32) on self.device for every shard."""
        if self._packed_enabled:
            for r0, r1 in self._blocks:
                if r1 > r0:
                    yield self._packed_coo(r0, r1)
            return
        if len(self._blocks) == 1 and self._cached_single is not None:
            yield self._cached_single
            return
        for r0, r1 in self._blocks:
            if r1 <= r0:
                continue
            row_loc, col, val = self._device_coo(r0, r1)
            if len(self._blocks) == 1:
                self._cached_single = (r0, r1, row_loc, col, val)
            yield r0, r1, row_loc, col, val

    def iter_row_range(self, start: int, end: int) -> Iterator[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Yield device shards covering ONLY contiguous row range [start, end) — O(nnz_range)!"""
        if end <= start:
            return
        if self._packed_enabled and self._row_cut is not None:
            s0 = start
            while s0 < end:
                e0 = min(end, int(self._row_cut.searchsorted(self._row_cut[s0] + self.max_block_nnz, side="right")) - 1)
                e0 += int(e0 < end and self._row_cut[e0] == self._row_cut[s0])
                if e0 <= s0:
                    e0 = min(end, s0 + 1)
                yield self._packed_coo(s0, e0)
                s0 = e0
            return
        if len(self._blocks) == 1 and self._cached_single is not None:
            r0, r1, rl, cl, vl = self._cached_single
            if start == r0 and end == r1:
                yield r0, r1, rl, cl, vl
                return
            p0 = int(torch.searchsorted(rl, start, side="left").item())
            p1 = int(torch.searchsorted(rl, end, side="left").item())
            yield start, end, rl[p0:p1] - int(start), cl[p0:p1], vl[p0:p1]
            return
        # Multi-shard or backed: slice strictly inside [start, end)
        s0 = start
        while s0 < end:
            if self._is_csr:
                e0 = min(end, int(np.searchsorted(self._row_cs, self._row_cs[s0] + self.max_block_nnz, side="right")) - 1)
                if e0 <= s0:
                    e0 = min(end, s0 + 1)
            else:
                e0 = min(end, s0 + self.read_chunk_rows)
            row_loc, col, val = self._device_coo(s0, e0)
            yield s0, e0, row_loc, col, val
            s0 = e0

    def fetch_rows_device_coo(self, row_ids_np: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather arbitrary row subset (in ordered coordinates) onto device as local COO."""
        if len(row_ids_np) == 0:
            return (
                torch.empty(0, dtype=torch.int32, device=self.device),
                torch.empty(0, dtype=torch.int32, device=self.device),
                torch.empty(0, dtype=torch.float32, device=self.device),
            )
        return self._csr_to_device_coo(self.fetch_rows_csr(row_ids_np))

    def fetch_rows_csr(self, row_ids_np: np.ndarray) -> sp.csr_matrix:
        """Gather complete rows in ordered coordinates, using the active-gene basis."""
        if self._is_compact:
            return self._source.rows(np.asarray(row_ids_np) if self.row_order is None else self.row_order[row_ids_np], None if self._all_active else self._col_map, self.n_vars)
        if self._is_csr:
            src_ids = self.row_order[row_ids_np] if self.row_order is not None else row_ids_np
            sub = self._source[src_ids]
            if not sp.isspmatrix_csr(sub):
                sub = sub.tocsr()
            if not self._all_active:
                sub = sub[:, self._act_idx].tocsr()
            if sub.dtype != np.float32:
                sub = sub.astype(np.float32)
            sub.sum_duplicates()
            sub.eliminate_zeros()
            return sub
        # Backed HDF5 gather: sort unique row ids for HDF5 read, then index locally
        src_ids = self.row_order[row_ids_np] if self.row_order is not None else row_ids_np
        uniq, inv = np.unique(src_ids, return_inverse=True)
        raw = self._source[uniq]
        sub_u = sp.csr_matrix(raw, dtype=np.float32) if not sp.issparse(raw) else raw.tocsr().astype(np.float32, copy=False)
        if not self._all_active:
            sub_u = sub_u[:, self._act_idx].tocsr()
        sub = sub_u[inv].tocsr()
        sub.sum_duplicates()
        sub.eliminate_zeros()
        return sub

    def clear_cache(self) -> None:
        self._held_sample = None
        self._cached_single = None
        self._packed = None
        self._packed_enabled = False
