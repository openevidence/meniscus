"""Zero-dependency reader for Panbiota PBX v1 (.pbx) single-cell files.

Implements the PBX1 v1 binary specification using only Python's standard library
(``base64``, ``json``, ``os``, ``struct``, ``urllib.error``, ``urllib.request``,
``zlib``) plus ``numpy`` and ``scipy.sparse``. Delegates to
``panbiota_atlas.open_pbx`` / ``PbxFile.open`` when installed, uses Zstandard
(``compression.zstd`` or ``zstandard``) for cell chunks when available, and
falls back transparently to deflate-raw gene shards for bit-identical counts
with zero additional dependencies.
"""
from __future__ import annotations

import base64
import binascii
import json
import math
import os
import struct
import urllib.error
import urllib.request
import zlib
from typing import Any, Iterator

import numpy as np

MAGIC = b"PBX1\x00\x00\x00\x00"
VERSION = 1
HEADER = struct.Struct("<8sHHIQIIIIIIQII")
HEADER_LENGTH = 64
CODEC_NONE, CODEC_ZSTD, CODEC_DEFLATE = 0, 1, 2
ESCAPE = 255
FRONT_READ = 256 * 1024
_MAX_DIR_RAW = 256 * 1024 * 1024
_MAX_SHARD_RAW = 1024 * 1024 * 1024
_MAX_TOTAL_RAW = 32 * 1024 * 1024 * 1024
_MAX_INT32 = (1 << 31) - 1
_MAX_EMPTY_AXIS = 1 << 24  # 16,777,216 cap for omitted counts / fallback labels

DTYPES = {
    "f32": "<f4", "f64": "<f8", "u8": "|u1", "i8": "|i1",
    "u16": "<u2", "u32": "<u4", "i32": "<i4",
}
_HELD_BACK_BARE = frozenset({
    "pseudotime",
    "flow",
    "branch",
    "fates",
    "fate_entropy",
    "cyclic_phase",
    "growth_rate",
})
_HELD_BACK_PREFIXES = ("rheon_", "X_rheon_")


class PbxError(ValueError):
    """Raised when a .pbx file is invalid, truncated, malformed, or fails CRC-32 verification."""


def _is_held_back_name(name: str) -> bool:
    """Return True for any held-back legacy block/column/obsm/uns key or rheon_* derivative."""
    s = str(name)
    bare = s[5:] if s.startswith("cell/") else s
    bare_x = bare[2:] if bare.startswith("X_") else bare
    if bare in _HELD_BACK_BARE or bare_x in _HELD_BACK_BARE:
        return True
    return (
        s.startswith(_HELD_BACK_PREFIXES)
        or bare.startswith(_HELD_BACK_PREFIXES)
        or bare_x.startswith(_HELD_BACK_PREFIXES)
    )


def _is_http_url(s: str) -> bool:
    low = s.lower()
    return low.startswith("http://") or low.startswith("https://")


def is_pbx_source(obj: Any) -> bool:
    """Return True when ``obj`` is a ``.pbx`` file path, ``.pbx`` HTTP(S) URL, or has PBX1 magic."""
    if isinstance(obj, PbxReader):
        return True
    if isinstance(obj, (str, os.PathLike)):
        s = os.fspath(obj)
        low = s.split("?", 1)[0].lower()
        if low.endswith(".pbx"):
            return True
        if not _is_http_url(s) and os.path.isfile(s):
            try:
                with open(s, "rb") as fh:
                    return fh.read(8) == MAGIC
            except OSError:
                return False
    return False


def _has_zstd() -> bool:
    try:
        from compression import zstd as _  # noqa: F401
        return True
    except Exception:
        pass
    try:
        import zstandard as _  # noqa: F401
        return True
    except Exception:
        return False


def _decompress(data: bytes, codec: int, raw_size: int) -> bytes:
    if raw_size < 0 or raw_size > _MAX_SHARD_RAW:
        raise PbxError(f"Invalid unpacked block size {raw_size}")
    try:
        if codec == CODEC_NONE:
            out = bytes(data)
        elif codec == CODEC_DEFLATE:
            out = zlib.decompress(data, -15, raw_size or 1)
        elif codec == CODEC_ZSTD:
            out = None
            try:
                from compression import zstd as _py_zstd
                out = _py_zstd.decompress(data)
            except Exception:
                pass
            if out is None:
                try:
                    import zstandard
                except ImportError as exc:
                    raise PbxError(
                        "Reading Zstandard-compressed .pbx cell chunks directly requires `zstandard` "
                        "(or Python 3.14 `compression.zstd`); install `zstandard` or use `read_counts_csr()` "
                        "which falls back automatically to deflate-raw gene shards."
                    ) from exc
                out = zstandard.ZstdDecompressor().decompress(data, max_output_size=raw_size)
        else:
            raise PbxError(f"Unsupported .pbx codec {codec}")
    except PbxError:
        raise
    except Exception as exc:
        raise PbxError(f"Failed to decompress .pbx block (codec={codec}): {exc}") from exc
    if len(out) != raw_size:
        raise PbxError(f"Unpacked block length {len(out)} != directory size {raw_size}")
    return out


def _unshuffle(buf: np.ndarray, dtype: np.dtype) -> np.ndarray:
    w = dtype.itemsize
    if w == 1:
        return buf.view(dtype)
    if buf.size % w != 0:
        raise PbxError(f"Shuffled buffer byte length {buf.size} is not divisible by itemsize {w}")
    n = buf.size // w
    if w == 2:
        return buf[:n].astype(np.uint16).__ior__(buf[n:].astype(np.uint16) << np.uint16(8)).view(dtype)
    return np.ascontiguousarray(buf.reshape(w, n).T).reshape(-1).view(dtype)


def _decode_array(raw: bytes, spec: dict[str, Any]) -> Any:
    try:
        at, size = int(spec["at"]), int(spec["bytes"])
        dt_str = spec["dtype"]
        shape = [int(d) for d in spec["shape"]]
    except (KeyError, TypeError, ValueError) as exc:
        raise PbxError(f"Malformed array descriptor: {exc}") from exc
    if at < 0 or size < 0 or at + size > len(raw) or any(d < 0 for d in shape):
        raise PbxError(f"{spec.get('name', '?')}: array slice [{at}:{at + size}] out of bounds for {len(raw)} bytes")
    name_lbl = spec.get("name", "?")
    if dt_str == "utf8":
        n = shape[0] if shape else 0
        try:
            out = raw[at : at + size].decode("utf-8").split("\n") if n else []
        except UnicodeDecodeError as exc:
            raise PbxError(f"{name_lbl}: invalid UTF-8 string block") from exc
        if len(out) != n:
            raise PbxError(f"{name_lbl}: decoded {len(out)} strings, expected {n}")
        return out
    if dt_str not in DTYPES:
        raise PbxError(f"{name_lbl}: unsupported dtype {dt_str!r}")
    dt = np.dtype(DTYPES[dt_str])
    expected_bytes = (math.prod(shape) if shape else 1) * dt.itemsize
    if size != expected_bytes:
        raise PbxError(f"{spec.get('name', '?')}: byte size {size} != expected {expected_bytes} for shape {shape}")
    buf = np.frombuffer(raw, np.uint8, size, at)
    arr = _unshuffle(buf, dt) if spec.get("filter") == "shuffle" else buf.view(dt)
    return arr.reshape(shape).copy()


def _decode_shard(
    raw: bytes, rows: int, nnz: int, width: int, lut: np.ndarray, axis_limit: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if rows < 0 or nnz < 0 or width not in (2, 4):
        raise PbxError(f"Invalid shard geometry: rows={rows}, nnz={nnz}, width={width}")
    b = np.frombuffer(raw, np.uint8)
    p = 4 * rows
    q = p + width * nnz
    if q + nnz > b.size:
        raise PbxError(f"Truncated count shard: need at least {q + nnz} bytes, got {b.size}")
    sizes = _unshuffle(b[:p], np.dtype("<u4"))
    if int(sizes.sum(dtype=np.uint64)) != nnz:
        raise PbxError(f"Shard row sizes sum to {int(sizes.sum(dtype=np.uint64))} != nnz {nnz}")
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    gaps = _unshuffle(b[p:q], dt)
    index = np.cumsum(gaps, dtype=dt)
    if nnz > 0:
        max_idx = int(index.max())
        if max_idx > _MAX_INT32:
            raise PbxError(f"Decoded sparse index {max_idx} exceeds int32 maximum {_MAX_INT32}")
        if axis_limit is not None and max_idx >= axis_limit:
            raise PbxError(f"Decoded sparse index {max_idx} out of bounds for axis length {axis_limit}")
    codes = b[q : q + nnz]
    values = lut[codes].copy()
    n_esc = int(np.count_nonzero(codes == ESCAPE))
    esc_bytes = b.size - (q + nnz)
    if esc_bytes != 4 * n_esc:
        raise PbxError(f"Shard escape tail has {esc_bytes} bytes, expected {4 * n_esc} for {n_esc} escape codes")
    if n_esc > 0:
        values[codes == ESCAPE] = _unshuffle(b[q + nnz :], np.dtype("<f4"))
    return sizes, index, values


def _dedup_names(names: list[str]) -> list[str]:
    """Deduplicate string index values deterministically using Scanpy/AnnData '-1', '-2' suffixes."""
    seen: dict[str, int] = {}
    out: list[str] = []
    for raw in names:
        s = str(raw)
        if s not in seen:
            seen[s] = 0
            out.append(s)
        else:
            k = seen[s] + 1
            cand = f"{s}-{k}"
            while cand in seen:
                k += 1
                cand = f"{s}-{k}"
            seen[s] = k
            seen[cand] = 0
            out.append(cand)
    return out


def _validate_categories_list(categories: Any, name: str) -> list[str]:
    if not isinstance(categories, list) or not all(isinstance(x, str) for x in categories):
        raise PbxError(f"Block {name!r} 'categories' must be a list of strings")
    if len(set(categories)) != len(categories):
        raise PbxError(f"Block {name!r} 'categories' contains duplicate category labels")
    return list(categories)


def _decode_category_array(codes: Any, categories: Any, name: str) -> np.ndarray:
    cats = _validate_categories_list(categories, name)
    c = np.asarray(codes)
    if c.ndim != 1:
        raise PbxError(f"Block {name!r} categorical codes must be 1-D, got {c.ndim}-D")
    if not np.issubdtype(c.dtype, np.integer):
        raise PbxError(f"Block {name!r} categorical codes must be integer, got {c.dtype}")
    if c.size > 0 and (int(c.min()) < -1 or int(c.max()) >= len(cats)):
        raise PbxError(f"Block {name!r} categorical code out of range [-1, {len(cats) - 1}]")
    return np.array([cats[int(i)] if int(i) >= 0 else "" for i in c.ravel()], dtype=object)


def _decode_categorical_codes(codes: Any, categories: Any, name: str) -> Any:
    import pandas as pd

    cats = _validate_categories_list(categories, name)
    c = np.asarray(codes)
    if c.ndim != 1:
        raise PbxError(f"Block {name!r} categorical codes must be 1-D, got {c.ndim}-D")
    if not np.issubdtype(c.dtype, np.integer):
        raise PbxError(f"Block {name!r} categorical codes must be integer, got {c.dtype}")
    if c.size > 0 and (int(c.min()) < -1 or int(c.max()) >= len(cats)):
        raise PbxError(f"Block {name!r} categorical code out of range [-1, {len(cats) - 1}]")
    try:
        return pd.Categorical.from_codes(c.astype(np.int64, copy=False), categories=cats)
    except (ValueError, TypeError) as exc:
        raise PbxError(f"Block {name!r} invalid categorical codes: {exc}") from exc

def _strip_held_back_anndata(adata: Any) -> None:
    """Strip all held-back legacy and rheon_* fields from obs, obsm, and uns['pbx']/uns['panbiota']."""
    drop_obs = [c for c in list(adata.obs.columns) if _is_held_back_name(c)]
    if drop_obs:
        adata.obs = adata.obs.drop(columns=drop_obs)
    if "X_meniscus" in adata.obsm:
        if "X_latent" not in adata.obsm:
            adata.obsm["X_latent"] = adata.obsm["X_meniscus"]
        del adata.obsm["X_meniscus"]
    for k in [k for k in list(adata.obsm.keys()) if _is_held_back_name(k)]:
        del adata.obsm[k]
    for uns_k in ("pbx", "panbiota"):
        if uns_k in adata.uns and isinstance(adata.uns[uns_k], dict):
            for k in [k for k in list(adata.uns[uns_k].keys()) if _is_held_back_name(k)]:
                del adata.uns[uns_k][k]


class _FileSource:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = os.fspath(path)
        try:
            self.actual_size: int | None = os.path.getsize(self.path)
            self._fh = open(self.path, "rb")
        except OSError as exc:
            raise PbxError(f"Cannot open .pbx file {self.path!r}: {exc}") from exc

    def read(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0:
            raise PbxError(f"Invalid read range offset={offset}, length={length}")
        self._fh.seek(offset)
        return self._fh.read(length)

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


class _HttpRangeSource:
    def __init__(self, url: str, timeout: float = 60.0):
        self.url = url
        self.timeout = timeout
        self.actual_size: int | None = None

    def read(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0:
            raise PbxError(f"Invalid HTTP Range offset={offset}, length={length}")
        if length == 0:
            return b""
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={offset}-{offset + length - 1}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = resp.read()
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
            raise PbxError(f"HTTP Range read failed for {self.url!r} at bytes={offset}-{offset + length - 1}: {exc}") from exc
        if len(data) == 0:
            raise PbxError(f"HTTP Range read returned empty body (short EOF) for {self.url!r} at offset {offset}")
        return data

    def close(self) -> None:
        pass


class PbxReader:
    """Lightweight reader for PBX v1 (``.pbx``) files and HTTP(S) Range URLs."""

    def __init__(self, source: str | os.PathLike[str]):
        s = os.fspath(source)
        self.path = s
        self._source = _HttpRangeSource(s) if _is_http_url(s) else _FileSource(s)
        try:
            self._front = self._source.read(0, FRONT_READ)
            if len(self._front) < HEADER_LENGTH or self._front[:8] != MAGIC:
                raise PbxError(f"Not a PBX v1 file: {s}")
            try:
                h = HEADER.unpack(self._front[:HEADER_LENGTH])
            except struct.error as exc:
                raise PbxError(f"Malformed PBX header: {exc}") from exc
            if (zlib.crc32(self._front[: HEADER_LENGTH - 4]) & 0xFFFFFFFF) != h[13]:
                raise PbxError("PBX header CRC-32 mismatch")
            self.version, hdr_len, self.flags, self.n_cells, self.n_genes = int(h[1]), int(h[2]), int(h[3]), int(h[4]), int(h[5])
            if self.version != VERSION:
                raise PbxError(f"Unsupported PBX version {self.version} (expected {VERSION})")
            if hdr_len < HEADER_LENGTH:
                raise PbxError(f"Invalid PBX header_length {hdr_len} < {HEADER_LENGTH}")
            if (
                self.n_cells < 0
                or self.n_genes < 0
                or self.n_cells > _MAX_INT32
                or self.n_genes > _MAX_INT32
                or (self.n_cells + 1) * 8 > _MAX_SHARD_RAW
                or (self.n_genes + 1) * 8 > _MAX_SHARD_RAW
            ):
                raise PbxError(f"PBX header dimensions out of bounds: n_cells={self.n_cells}, n_genes={self.n_genes}")
            dir_offset, dir_length, dir_raw, dir_crc = int(h[6]), int(h[7]), int(h[8]), int(h[9])
            self.data_offset, self.file_length, self.front_length = int(h[10]), int(h[11]), int(h[12])

            if dir_offset < HEADER_LENGTH or dir_length == 0 or dir_raw == 0 or dir_raw > _MAX_DIR_RAW:
                raise PbxError(f"Invalid PBX directory bounds: offset={dir_offset}, size={dir_length}, raw={dir_raw}")
            if dir_offset + dir_length > self.data_offset or self.data_offset > self.file_length:
                raise PbxError(
                    f"PBX header offsets out of bounds: dir=[{dir_offset},{dir_offset + dir_length}], "
                    f"data_offset={self.data_offset}, file_length={self.file_length}"
                )
            if self._source.actual_size is not None and self._source.actual_size < self.file_length:
                raise PbxError(
                    f"Truncated PBX file: actual size {self._source.actual_size} < header file_length {self.file_length}"
                )

            packed = self._fetch(dir_offset, dir_length)
            if (zlib.crc32(packed) & 0xFFFFFFFF) != dir_crc:
                raise PbxError("PBX directory CRC-32 mismatch")
            try:
                self.directory: dict[str, Any] = json.loads(_decompress(packed, CODEC_DEFLATE, dir_raw))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise PbxError(f"Malformed PBX JSON directory: {exc}") from exc
            if not isinstance(self.directory, dict):
                raise PbxError("PBX directory root must be a JSON object")
            meta_raw = self.directory.get("meta", {})
            if meta_raw is None:
                meta_raw = {}
            if not isinstance(meta_raw, dict):
                raise PbxError("PBX directory 'meta' must be a JSON object")
            self.meta: dict[str, Any] = {
                str(k): v for k, v in meta_raw.items()
                if not _is_held_back_name(str(k))
            }
            blocks_raw = self.directory.get("blocks", [])
            if blocks_raw is None:
                blocks_raw = []
            if not isinstance(blocks_raw, list):
                raise PbxError("PBX directory 'blocks' must be a JSON array")
            self.blocks: dict[str, dict[str, Any]] = {}
            for b in blocks_raw:
                if not isinstance(b, dict) or not isinstance(b.get("name"), str):
                    raise PbxError("Malformed PBX block entry in directory")
                if _is_held_back_name(b["name"]) or _is_held_back_name(str(b.get("source", ""))):
                    continue
                self.blocks[b["name"]] = b
            self._lut = np.zeros(256, np.float32)
            c = self.directory.get("counts")
            if c is not None and not isinstance(c, dict):
                raise PbxError("PBX directory 'counts' must be a JSON object or null")
            if c:
                try:
                    raw_d = base64.b64decode(c["dictionary"], validate=True)
                except (KeyError, TypeError, ValueError, binascii.Error) as exc:
                    raise PbxError(f"Malformed PBX counts value dictionary: {exc}") from exc
                if len(raw_d) % 4 != 0:
                    raise PbxError(f"PBX value dictionary byte length {len(raw_d)} is not a multiple of 4")
                d = np.frombuffer(raw_d, "<f4")
                if d.size > 256:
                    raise PbxError(f"PBX value dictionary has {d.size} entries (> 256)")
                self._lut[: d.size] = d
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._source.close()

    def __enter__(self) -> "PbxReader":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _fetch(self, offset: int, size: int) -> bytes:
        if offset < 0 or size < 0 or offset + size > self.file_length:
            raise PbxError(f"PBX read [{offset}, {offset + size}) exceeds file_length {self.file_length}")
        if offset + size <= len(self._front):
            return self._front[offset : offset + size]
        out = self._source.read(offset, size)
        if len(out) != size:
            raise PbxError(f"Truncated PBX read at {offset}: wanted {size} bytes, got {len(out)}")
        return out

    def _read_block(self, name: str) -> dict[str, Any]:
        b = self.blocks[name]
        try:
            off, sz, raw_sz, codec, crc = int(b["offset"]), int(b["size"]), int(b["raw"]), int(b["codec"]), int(b["crc"])
        except (KeyError, TypeError, ValueError) as exc:
            raise PbxError(f"Malformed block descriptor {name!r}: {exc}") from exc
        if off < 0 or sz < 0 or raw_sz < 0 or self.data_offset + off + sz > self.file_length:
            raise PbxError(f"Block {name!r} range [{self.data_offset + off}, {self.data_offset + off + sz}) out of bounds")
        packed = self._fetch(self.data_offset + off, sz)
        if (zlib.crc32(packed) & 0xFFFFFFFF) != crc:
            raise PbxError(f"CRC-32 mismatch on block {name!r}")
        raw = _decompress(packed, codec, raw_sz)
        arrs = b.get("arrays")
        if not isinstance(arrs, list):
            raise PbxError(f"Block {name!r} missing valid 'arrays' list")
        out: dict[str, Any] = {}
        for a in arrs:
            if not isinstance(a, dict) or not isinstance(a.get("name"), str):
                raise PbxError(f"Malformed array entry in block {name!r}")
            out[a["name"]] = _decode_array(raw, a)
        return out

    def _validate_shard_table(self, t: dict[str, Any], axis_len: int, label: str) -> tuple[list[int], int]:
        """Validate all shard offsets, sizes, raw lengths, and values BEFORE allocating output arrays."""
        try:
            starts = [int(x) for x in t["start"]]
            width = int(t["index_width"])
            codec = int(t["codec"])
            offsets = [int(x) for x in t["offset"]]
            sizes = [int(x) for x in t["size"]]
            raws = [int(x) for x in t["raw"]]
            vals = [int(x) for x in t["values"]]
            crcs = [int(x) for x in t["crc"]]
        except (KeyError, TypeError, ValueError) as exc:
            raise PbxError(f"Malformed {label} shard table: {exc}") from exc
        if width not in (2, 4) or codec not in (CODEC_NONE, CODEC_ZSTD, CODEC_DEFLATE):
            raise PbxError(f"Invalid {label} shard width={width} or codec={codec}")
        n_sh = len(starts) - 1
        if n_sh < 0 or starts[0] != 0 or starts[-1] != axis_len:
            raise PbxError(f"Invalid {label} shard start boundaries: {starts[:3]}..{starts[-1:]}")
        for key_name, seq in (("offset", offsets), ("size", sizes), ("raw", raws), ("values", vals), ("crc", crcs)):
            if len(seq) != n_sh:
                raise PbxError(f"{label} shard table {key_name!r} length {len(seq)} != {n_sh}")
        total_nnz = 0
        total_raw = 0
        for i in range(n_sh):
            a, b = starts[i], starts[i + 1]
            if b < a:
                raise PbxError(f"Non-monotone {label} shard starts at index {i}")
            off, sz, raw_s, val = offsets[i], sizes[i], raws[i], vals[i]
            if off < 0 or sz < 0 or raw_s < 0 or val < 0:
                raise PbxError(f"Negative {label} shard metadata at index {i}")
            if self.data_offset + off + sz > self.file_length:
                raise PbxError(
                    f"{label} shard {i} byte range [{self.data_offset + off}, {self.data_offset + off + sz}) exceeds file_length {self.file_length}"
                )
            if raw_s > _MAX_SHARD_RAW:
                raise PbxError(f"{label} shard {i} unpacked size {raw_s} exceeds limit {_MAX_SHARD_RAW}")
            min_raw = 4 * (b - a) + (width + 1) * val
            if raw_s < min_raw:
                raise PbxError(f"{label} shard {i} unpacked size {raw_s} < minimum {min_raw} for rows={b - a}, nnz={val}")
            total_nnz += val
            total_raw += raw_s
            if total_raw > _MAX_TOTAL_RAW:
                raise PbxError(f"Total unpacked {label} shard bytes {total_raw} exceeds limit {_MAX_TOTAL_RAW}")
        return starts, total_nnz

    @property
    def cell_columns(self) -> list[str]:
        return [n[5:] for n in self.blocks if n.startswith("cell/")]

    def gene_names(self) -> list[str]:
        if "gene/name" in self.blocks:
            vals = self._read_block("gene/name")
            if not vals:
                raise PbxError("Block 'gene/name' contains no arrays")
            out = list(next(iter(vals.values())))
            if len(out) != self.n_genes:
                raise PbxError(f"Block 'gene/name' length {len(out)} != n_genes {self.n_genes}")
            return out
        if self.n_genes > _MAX_EMPTY_AXIS:
            raise PbxError(f"PBX missing 'gene/name' with n_genes={self.n_genes} exceeding limit {_MAX_EMPTY_AXIS}")
        return [f"gene_{i}" for i in range(self.n_genes)]

    def gene_ids(self) -> list[str]:
        if "gene/id" in self.blocks:
            vals = self._read_block("gene/id")
            if not vals:
                raise PbxError("Block 'gene/id' contains no arrays")
            out = list(next(iter(vals.values())))
            if len(out) != self.n_genes:
                raise PbxError(f"Block 'gene/id' length {len(out)} != n_genes {self.n_genes}")
            return out
        return self.gene_names()

    def barcodes(self) -> list[str]:
        if "cell/barcode" in self.blocks:
            vals = self._read_block("cell/barcode")
            if not vals:
                raise PbxError("Block 'cell/barcode' contains no arrays")
            out = list(next(iter(vals.values())))
            if len(out) != self.n_cells:
                raise PbxError(f"Block 'cell/barcode' length {len(out)} != n_cells {self.n_cells}")
            return out
        if self.n_cells > _MAX_EMPTY_AXIS:
            raise PbxError(f"PBX missing 'cell/barcode' with n_cells={self.n_cells} exceeding limit {_MAX_EMPTY_AXIS}")
        return [str(i) for i in range(self.n_cells)]

    def _read_first_array(self, name: str) -> Any:
        vals = self._read_block(name)
        if not vals:
            raise PbxError(f"Block {name!r} contains no arrays")
        return next(iter(vals.values()))

    def xy(self) -> np.ndarray | None:
        return self._read_first_array("cell/xy") if "cell/xy" in self.blocks else None

    def spatial(self) -> np.ndarray | None:
        return self._read_first_array("cell/spatial") if "cell/spatial" in self.blocks else None

    def latent(self) -> np.ndarray | None:
        return self._read_first_array("latent") if "latent" in self.blocks else None

    def cell_column(self, name: str) -> Any:
        b = self.blocks[f"cell/{name}"]
        arr = self._read_first_array(b["name"])
        if "categories" in b:
            return _decode_category_array(arr, b["categories"], b["name"])
        return arr

    def iter_cell_chunks(self) -> Iterator[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
        """Yield ``(row_start, row_end, indptr, indices, data)`` CSR chunks over cells."""
        c = self.directory.get("counts")
        if not c or "cells" not in c:
            return
        t = c["cells"]
        if not isinstance(t, dict):
            raise PbxError("Malformed PBX cell shard table descriptor")
        starts, _ = self._validate_shard_table(t, self.n_cells, "cell")
        width = int(t["index_width"])
        codec = int(t["codec"])
        for i in range(len(starts) - 1):
            a, b = starts[i], starts[i + 1]
            off, sz = int(t["offset"][i]), int(t["size"][i])
            packed = self._fetch(self.data_offset + off, sz)
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on cell chunk {i}")
            raw = _decompress(packed, codec, int(t["raw"][i]))
            sizes, idx, vals = _decode_shard(raw, b - a, int(t["values"][i]), width, self._lut, axis_limit=self.n_genes)
            indptr = np.empty(b - a + 1, dtype=np.int64)
            indptr[0] = 0
            np.cumsum(sizes, dtype=np.int64, out=indptr[1:])
            yield a, b, indptr, idx.astype(np.int32, copy=False), vals

    def read_counts_csr(self, *, force_gene_fallback: bool = False, round_counts: bool = False):
        """Return full ``(n_cells, n_genes)`` float32 ``scipy.sparse.csr_matrix``.

        Preserves exact bit-for-bit float32 values by default; when ``round_counts=True``,
        rounds fractional counts via nearest-integer ``np.rint`` (never floor truncation).
        """
        from scipy import sparse

        c = self.directory.get("counts")
        if not c:
            if self.n_cells > _MAX_EMPTY_AXIS or self.n_genes > _MAX_EMPTY_AXIS:
                raise PbxError(
                    f"PBX omits 'counts' with dimensions ({self.n_cells}, {self.n_genes}) exceeding limit {_MAX_EMPTY_AXIS}"
                )
            return sparse.csr_matrix((self.n_cells, self.n_genes), dtype=np.float32)

        t_cells = c.get("cells")
        if t_cells is not None and not isinstance(t_cells, dict):
            raise PbxError("Malformed PBX cell shard table descriptor")
        cell_codec = -1
        if t_cells is not None:
            try:
                cell_codec = int(t_cells.get("codec", -1))
            except (TypeError, ValueError) as exc:
                raise PbxError(f"Malformed PBX cell shard codec: {exc}") from exc
        can_use_cells = (
            not force_gene_fallback
            and t_cells is not None
            and (cell_codec != CODEC_ZSTD or _has_zstd())
        )
        if can_use_cells:
            _, total_nnz = self._validate_shard_table(t_cells, self.n_cells, "cell")
            indptr = np.empty(self.n_cells + 1, dtype=np.int64)
            indptr[0] = 0
            indices = np.empty(total_nnz, dtype=np.int32)
            data = np.empty(total_nnz, dtype=np.float32)
            pos = 0
            for a, b, sub_ptr, sub_idx, sub_val in self.iter_cell_chunks():
                nnz = sub_val.size
                indptr[a + 1 : b + 1] = pos + sub_ptr[1:]
                indices[pos : pos + nnz] = sub_idx
                data[pos : pos + nnz] = sub_val
                pos += nnz
            X = sparse.csr_matrix((data, indices, indptr), shape=(self.n_cells, self.n_genes))
        else:
            if not isinstance(c.get("genes"), dict):
                raise PbxError("PBX counts table missing valid deflate-raw gene shards")
            t_genes = c["genes"]
            starts, total_nnz = self._validate_shard_table(t_genes, self.n_genes, "gene")
            width = int(t_genes["index_width"])
            codec = int(t_genes["codec"])
            g_indptr = np.empty(self.n_genes + 1, dtype=np.int64)
            g_indptr[0] = 0
            g_indices = np.empty(total_nnz, dtype=np.int32)
            g_data = np.empty(total_nnz, dtype=np.float32)
            pos = 0
            for i in range(len(starts) - 1):
                a, b = starts[i], starts[i + 1]
                off, sz = int(t_genes["offset"][i]), int(t_genes["size"][i])
                packed = self._fetch(self.data_offset + off, sz)
                if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t_genes["crc"][i]):
                    raise PbxError(f"CRC-32 mismatch on gene shard {i}")
                raw = _decompress(packed, codec, int(t_genes["raw"][i]))
                sizes, idx, vals = _decode_shard(raw, b - a, int(t_genes["values"][i]), width, self._lut, axis_limit=self.n_cells)
                nnz = vals.size
                np.cumsum(sizes, dtype=np.int64, out=g_indptr[a + 1 : b + 1])
                g_indptr[a + 1 : b + 1] += pos
                g_indices[pos : pos + nnz] = idx.astype(np.int32, copy=False)
                g_data[pos : pos + nnz] = vals
                pos += nnz
            X = sparse.csc_matrix((g_data, g_indices, g_indptr), shape=(self.n_cells, self.n_genes)).tocsr()

        if round_counts and X.nnz > 0:
            np.rint(X.data, out=X.data)
            X.eliminate_zeros()
        return X

    def to_dict(
        self,
        *,
        load_counts: bool = True,
        round_counts: bool = False,
        cell_indices: np.ndarray | list[int] | slice | None = None,
    ) -> dict[str, Any]:
        """Return a plain dict ``{X, barcodes, obs, var, obsm, uns, shape}`` without ``anndata``/``pandas``."""
        obs: dict[str, Any] = {}
        obsm: dict[str, np.ndarray] = {}
        for col in self.cell_columns:
            if col == "barcode" or _is_held_back_name(col):
                continue
            b = self.blocks[f"cell/{col}"]
            arr = self._read_first_array(b["name"])
            arr_len = len(arr) if isinstance(arr, list) else (int(arr.shape[0]) if hasattr(arr, "shape") and arr.ndim >= 1 else -1)
            if arr_len != self.n_cells:
                raise PbxError(f"Block {b['name']!r} length {arr_len} != n_cells {self.n_cells}")
            if "categories" in b:
                obs[col] = _decode_category_array(arr, b["categories"], b["name"])
            elif isinstance(arr, np.ndarray) and arr.ndim > 1:
                obsm["spatial" if col == "spatial" else f"X_{col}"] = arr
            else:
                obs[col] = arr
        lat = self.latent()
        if lat is not None:
            obsm["X_latent"] = lat
        var: dict[str, Any] = {"gene_name": self.gene_names(), "gene_id": self.gene_ids()}
        if "gene/svg" in self.blocks:
            b_svg = self.blocks["gene/svg"]
            svg = self._read_block("gene/svg")
            if "qval" not in svg or "category" not in svg:
                raise PbxError("Block 'gene/svg' missing required 'qval' or 'category' arrays")
            var["svg_qval"] = svg["qval"]
            if "categories" in b_svg:
                var["svg_category"] = _decode_category_array(svg["category"], b_svg["categories"], "gene/svg")
            else:
                var["svg_category"] = svg["category"]
        X = self.read_counts_csr(round_counts=round_counts) if load_counts else None
        barcodes = self.barcodes()
        n_obs_out = self.n_cells
        if cell_indices is not None:
            idx = np.arange(self.n_cells)[cell_indices]
            n_obs_out = int(idx.size)
            barcodes = [barcodes[int(i)] for i in idx.tolist()]
            if X is not None:
                X = X[idx].tocsr()
            for k, v in list(obs.items()):
                obs[k] = np.asarray(v)[idx] if isinstance(v, np.ndarray) else [v[int(i)] for i in idx.tolist()]
            for k, v in list(obsm.items()):
                obsm[k] = np.asarray(v)[idx]
            if X is not None and "n_umis" in obs:
                obs["n_umis"] = np.asarray(X.sum(axis=1), dtype=np.float32).ravel()
        return {
            "X": X,
            "barcodes": barcodes,
            "obs": obs,
            "var": var,
            "obsm": obsm,
            "uns": {"pbx": dict(self.meta)},
            "shape": (n_obs_out, self.n_genes),
        }

    def to_anndata(
        self,
        *,
        load_counts: bool = True,
        round_counts: bool = False,
        cell_indices: np.ndarray | list[int] | slice | None = None,
    ):
        """Materialize as an ``anndata.AnnData`` with deduplicated ``obs_names`` / ``var_names``."""
        try:
            import anndata as ad
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "read_pbx(..., as_anndata=True) requires optional dependencies 'anndata' and 'pandas'; "
                "install 'meniscus-sc[anndata]' or pass as_anndata=False."
            ) from exc

        obs: dict[str, Any] = {}
        obsm: dict[str, np.ndarray] = {}
        for col in self.cell_columns:
            if col == "barcode" or _is_held_back_name(col):
                continue
            b = self.blocks[f"cell/{col}"]
            arr = self._read_first_array(b["name"])
            arr_len = len(arr) if isinstance(arr, list) else (int(arr.shape[0]) if hasattr(arr, "shape") and arr.ndim >= 1 else -1)
            if arr_len != self.n_cells:
                raise PbxError(f"Block {b['name']!r} length {arr_len} != n_cells {self.n_cells}")
            if "categories" in b:
                obs[col] = _decode_categorical_codes(arr, b["categories"], b["name"])
            elif isinstance(arr, np.ndarray) and arr.ndim > 1:
                obsm["spatial" if col == "spatial" else f"X_{col}"] = arr
            else:
                obs[col] = arr
        lat = self.latent()
        if lat is not None:
            obsm["X_latent"] = lat
        X = self.read_counts_csr(round_counts=round_counts) if load_counts else None
        gene_names = self.gene_names()
        gene_ids = self.gene_ids()
        var_index = _dedup_names(gene_names if "gene/name" in self.blocks else gene_ids)
        obs_index = _dedup_names(self.barcodes())
        a = ad.AnnData(
            X=X,
            obs=pd.DataFrame(obs, index=pd.Index(obs_index)),
            var=pd.DataFrame(
                {"gene_name": gene_names, "gene_id": gene_ids},
                index=pd.Index(var_index),
            ),
            obsm=obsm,
        )
        if "gene/svg" in self.blocks:
            b_svg = self.blocks["gene/svg"]
            svg = self._read_block("gene/svg")
            if "qval" not in svg or "category" not in svg:
                raise PbxError("Block 'gene/svg' missing required 'qval' or 'category' arrays")
            a.var["svg_qval"] = svg["qval"]
            if "categories" in b_svg:
                a.var["svg_category"] = _decode_categorical_codes(svg["category"], b_svg["categories"], "gene/svg")
            else:
                a.var["svg_category"] = pd.Categorical(svg["category"])
        a.uns["pbx"] = {k: v for k, v in self.meta.items() if isinstance(v, (str, int, float)) and not _is_held_back_name(k)}
        _strip_held_back_anndata(a)
        if cell_indices is not None:
            a = a[cell_indices].copy()
            if a.X is not None and "n_umis" in a.obs.columns:
                a.obs["n_umis"] = np.asarray(a.X.sum(axis=1), dtype=np.float32).ravel()
        return a


def _try_panbiota_anndata(
    source: str | os.PathLike[str],
    *,
    load_counts: bool,
    round_counts: bool,
    cell_indices: np.ndarray | list[int] | slice | None,
) -> Any | None:
    """Delegate to ``panbiota_atlas`` when installed, normalizing var/obs/uns and stripping all held-back blocks."""
    try:
        import panbiota_atlas as _pba  # type: ignore[import-not-found]
    except Exception:
        return None
    s = os.fspath(source)
    pba_err = getattr(_pba, "PbxError", ())
    open_fn = getattr(_pba, "open_pbx", None)
    pbx_cls = getattr(_pba, "PbxFile", None)
    try:
        if open_fn is not None:
            # Normalize uppercase HTTP(S) schemes before delegating to panbiota_atlas.open_pbx
            s_open = s[:7].lower() + s[7:] if s.lower().startswith("http://") else (s[:8].lower() + s[8:] if s.lower().startswith("https://") else s)
            pf = open_fn(s_open)
        elif pbx_cls is not None and hasattr(pbx_cls, "open"):
            pf = pbx_cls.open(s)
        elif pbx_cls is not None:
            pf = pbx_cls(s)
        else:
            return None
        with pf:
            pf_nc = int(getattr(pf, "n_cells", 0))
            pf_ng = int(getattr(pf, "n_genes", 0))
            if (
                pf_nc < 0
                or pf_ng < 0
                or pf_nc > _MAX_INT32
                or pf_ng > _MAX_INT32
                or (pf_nc + 1) * 8 > _MAX_SHARD_RAW
                or (pf_ng + 1) * 8 > _MAX_SHARD_RAW
            ):
                raise PbxError(f"PBX header dimensions out of bounds: n_cells={pf_nc}, n_genes={pf_ng}")
            pf_dir = getattr(pf, "directory", None)
            if isinstance(pf_dir, dict) and not pf_dir.get("counts") and (pf_nc > _MAX_EMPTY_AXIS or pf_ng > _MAX_EMPTY_AXIS):
                raise PbxError(f"PBX omits 'counts' with dimensions ({pf_nc}, {pf_ng}) exceeding limit {_MAX_EMPTY_AXIS}")
            adata = pf.to_anndata()
    except PbxError:
        raise
    except (MemoryError, OverflowError) as exc:
        raise PbxError(f"Malformed PBX allocation failure: {exc}") from exc
    except Exception as exc:
        if pba_err and isinstance(exc, pba_err):
            raise PbxError(str(exc)) from exc
        return None

    if not load_counts:
        adata.X = None
    if "pbx" not in adata.uns and isinstance(adata.uns.get("panbiota"), dict):
        adata.uns["pbx"] = dict(adata.uns["panbiota"])
    _strip_held_back_anndata(adata)
    if "gene_id" not in adata.var.columns:
        adata.var["gene_id"] = adata.var_names.astype(str)
    if "gene_name" not in adata.var.columns:
        adata.var["gene_name"] = adata.var_names.astype(str)
    else:
        adata.var_names = _dedup_names([str(v) for v in adata.var["gene_name"].tolist()])
    adata.obs_names = _dedup_names([str(v) for v in adata.obs_names.tolist()])
    adata.obs.index.name = None
    adata.var.index.name = None
    if round_counts and adata.X is not None and hasattr(adata.X, "data"):
        np.rint(adata.X.data, out=adata.X.data)
        if hasattr(adata.X, "eliminate_zeros"):
            adata.X.eliminate_zeros()
    if cell_indices is not None:
        adata = adata[cell_indices].copy()
        if adata.X is not None and "n_umis" in adata.obs.columns:
            adata.obs["n_umis"] = np.asarray(adata.X.sum(axis=1), dtype=np.float32).ravel()
    return adata


def read_pbx(
    source: str | os.PathLike[str] | PbxReader,
    *,
    as_anndata: bool = True,
    load_counts: bool = True,
    round_counts: bool = False,
    cell_indices: np.ndarray | list[int] | slice | None = None,
) -> Any:
    """Read a ``.pbx`` file path, HTTP(S) Range URL, or ``PbxReader`` into an ``AnnData`` (default) or dict."""
    if isinstance(source, PbxReader):
        return (
            source.to_anndata(load_counts=load_counts, round_counts=round_counts, cell_indices=cell_indices)
            if as_anndata
            else source.to_dict(load_counts=load_counts, round_counts=round_counts, cell_indices=cell_indices)
        )
    if as_anndata and load_counts:
        delegated = _try_panbiota_anndata(
            source, load_counts=load_counts, round_counts=round_counts, cell_indices=cell_indices
        )
        if delegated is not None:
            return delegated
    with PbxReader(source) as reader:
        return (
            reader.to_anndata(load_counts=load_counts, round_counts=round_counts, cell_indices=cell_indices)
            if as_anndata
            else reader.to_dict(load_counts=load_counts, round_counts=round_counts, cell_indices=cell_indices)
        )
