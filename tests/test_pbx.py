"""Self-contained tests for PBX v1 (.pbx) ingestion, CLI, gene alignment, and zero-row lineage guard."""
from __future__ import annotations

import base64
import functools
import http.server
import json
import os
import pathlib
import struct
import sys
import threading
import zlib

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp
import torch

import meniscus
from meniscus import Meniscus


def _shuffle(arr: np.ndarray) -> bytes:
    raw = np.ascontiguousarray(arr).view(np.uint8)
    w = arr.dtype.itemsize
    if w == 1:
        return raw.tobytes()
    return np.ascontiguousarray(raw.reshape(-1, w).T).tobytes()


def _deflate_raw(payload: bytes) -> bytes:
    co = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
    return co.compress(payload) + co.flush()


def _encode_shard(X_sub: sp.csr_matrix, lut_map: dict[float, int], index_width: int) -> tuple[bytes, int]:
    sizes = np.diff(X_sub.indptr).astype("<u4")
    idx_dt = np.dtype("<u2") if index_width == 2 else np.dtype("<u4")
    idx_raw = X_sub.indices.astype(idx_dt, copy=False)
    nnz = int(idx_raw.size)
    if nnz > 0:
        gaps = np.empty(nnz, dtype=idx_dt)
        gaps[0] = idx_raw[0]
        if nnz > 1:
            gaps[1:] = idx_raw[1:] - idx_raw[:-1]
    else:
        gaps = np.empty(0, dtype=idx_dt)
    vals = X_sub.data.astype("<f4", copy=False)
    codes = np.empty(nnz, dtype=np.uint8)
    escapes = []
    for i, v in enumerate(vals.tolist()):
        c = lut_map.get(v)
        if c is None:
            codes[i] = 255
            escapes.append(v)
        else:
            codes[i] = c
    esc_arr = np.asarray(escapes, dtype="<f4")
    raw = _shuffle(sizes) + _shuffle(gaps) + codes.tobytes() + (_shuffle(esc_arr) if esc_arr.size else b"")
    return raw, nnz


def write_synthetic_pbx(
    path: pathlib.Path,
    X: sp.csr_matrix,
    *,
    barcodes: list[str],
    gene_names: list[str],
    gene_ids: list[str] | None = None,
    clusters: list[str] | None = None,
    xy: np.ndarray | None = None,
    extra_float_col: tuple[str, np.ndarray] | None = None,
    svg_categories: list[str] | None = None,
    include_held_back: bool = False,
    cell_codec: int = 2,
) -> pathlib.Path:
    """Pure-stdlib PBX1 v1 writer producing spec-compliant CRC-checked .pbx files."""
    X_csr = X.tocsr().astype(np.float32)
    X_csr.sort_indices()
    X_csc = X_csr.tocsc()
    X_csc.sort_indices()
    n_cells, n_genes = X_csr.shape

    if X_csr.nnz > 0:
        uniq, cnts = np.unique(X_csr.data, return_counts=True)
        order = np.argsort(-cnts)[:255]
        dict_vals = uniq[order].astype("<f4")
    else:
        dict_vals = np.empty(0, dtype="<f4")
    lut_map = {float(v): i for i, v in enumerate(dict_vals.tolist())}

    payload_parts: list[bytes] = []
    rel_off = 0

    def append_aligned(blob: bytes) -> int:
        nonlocal rel_off
        pad = (-rel_off) % 8
        if pad:
            payload_parts.append(b"\x00" * pad)
            rel_off += pad
        start = rel_off
        payload_parts.append(blob)
        rel_off += len(blob)
        return start

    blocks: list[dict] = []

    def add_block(name: str, btype: str, arrays_spec: list[tuple[str, str, list[int], bytes, str | None]], extra: dict | None = None):
        raw_parts, arr_meta, at = [], [], 0
        for aname, adtype, ashape, abytes, afilt in arrays_spec:
            raw_parts.append(abytes)
            entry = {"name": aname, "dtype": adtype, "shape": ashape, "at": at, "bytes": len(abytes)}
            if afilt:
                entry["filter"] = afilt
            arr_meta.append(entry)
            at += len(abytes)
        raw_blob = b"".join(raw_parts)
        packed = _deflate_raw(raw_blob)
        off = append_aligned(packed)
        blk = {
            "name": name, "type": btype, "codec": 2, "offset": off,
            "size": len(packed), "raw": len(raw_blob),
            "crc": zlib.crc32(packed) & 0xFFFFFFFF, "arrays": arr_meta,
        }
        if extra:
            blk.update(extra)
        blocks.append(blk)

    if xy is not None:
        xy32 = np.ascontiguousarray(xy, dtype="<f4")
        add_block("cell/xy", "view", [("xy", "f32", list(xy32.shape), _shuffle(xy32), "shuffle")])
    if clusters is not None:
        cats = sorted(set(clusters))
        cat_map = {c: i for i, c in enumerate(cats)}
        codes = np.asarray([cat_map[c] for c in clusters], dtype=np.uint8)
        add_block("cell/cluster", "view", [("cluster", "u8", [n_cells], codes.tobytes(), None)], extra={"categories": cats})
    if extra_float_col is not None:
        cname, carr = extra_float_col
        c32 = np.ascontiguousarray(carr, dtype="<f4")
        add_block(f"cell/{cname}", "column", [(cname, "f32", [n_cells], _shuffle(c32), "shuffle")])
    if include_held_back:
        z = np.zeros(n_cells, dtype="<f4")
        for hb in ("cell/pseudotime", "cell/flow", "cell/branch", "cell/fates", "cell/fate_entropy", "cell/cyclic_phase", "cell/growth_rate"):
            add_block(hb, "column", [(hb[5:], "f32", [n_cells], _shuffle(z), "shuffle")])

    n_umis = np.asarray(X_csr.sum(axis=1), dtype="<f4").ravel()
    add_block("cell/n_umis", "column", [("n_umis", "f32", [n_cells], _shuffle(n_umis), "shuffle")])
    add_block("cell/barcode", "column", [("barcode", "utf8", [n_cells], "\n".join(barcodes).encode("utf-8"), None)])
    add_block("gene/name", "gene", [("name", "utf8", [n_genes], "\n".join(gene_names).encode("utf-8"), None)])
    if gene_ids is not None:
        add_block("gene/id", "gene", [("id", "utf8", [n_genes], "\n".join(gene_ids).encode("utf-8"), None)])
    if svg_categories is not None:
        qvals = np.linspace(0.0, 1.0, n_genes, dtype="<f8")
        qvals[0] = np.nan
        scodes = (np.arange(n_genes) % len(svg_categories)).astype(np.uint8)
        add_block(
            "gene/svg", "gene",
            [("qval", "f64", [n_genes], _shuffle(qvals), "shuffle"), ("category", "u8", [n_genes], scodes.tobytes(), None)],
            extra={"categories": svg_categories},
        )

    g_width = 2 if n_cells <= 65536 else 4
    g_starts, g_off, g_sz, g_raw, g_val, g_crc = [0], [], [], [], [], []
    X_g_csr = X_csc.T.tocsr()
    for g0 in range(0, n_genes, 64):
        g1 = min(n_genes, g0 + 64)
        raw_s, nnz_s = _encode_shard(X_g_csr[g0:g1], lut_map, g_width)
        packed = _deflate_raw(raw_s)
        off = append_aligned(packed)
        g_starts.append(g1); g_off.append(off); g_sz.append(len(packed)); g_raw.append(len(raw_s)); g_val.append(nnz_s)
        g_crc.append(zlib.crc32(packed) & 0xFFFFFFFF)

    c_width = 2 if n_genes <= 65536 else 4
    c_starts, c_off, c_sz, c_raw, c_val, c_crc = [0], [], [], [], [], []
    for c0 in range(0, n_cells, 128):
        c1 = min(n_cells, c0 + 128)
        raw_s, nnz_s = _encode_shard(X_csr[c0:c1], lut_map, c_width)
        packed = _deflate_raw(raw_s) if cell_codec == 2 else raw_s
        off = append_aligned(packed)
        c_starts.append(c1); c_off.append(off); c_sz.append(len(packed)); c_raw.append(len(raw_s)); c_val.append(nnz_s)
        c_crc.append(zlib.crc32(packed) & 0xFFFFFFFF)

    directory = {
        "format": "pbx", "version": 1,
        "meta": {"accession": "SYNTH0001", "species": "homo_sapiens", "modality": "rna", "matrix": "molecule counts", "packer": "1.0.0"},
        "blocks": blocks,
        "counts": {
            "dictionary": base64.b64encode(dict_vals.tobytes()).decode("ascii"),
            "escape": 255,
            "genes": {"codec": 2, "index_width": g_width, "start": g_starts, "offset": g_off, "size": g_sz, "raw": g_raw, "values": g_val, "crc": g_crc},
            "cells": {"codec": cell_codec, "index_width": c_width, "start": c_starts, "offset": c_off, "size": c_sz, "raw": c_raw, "values": c_val, "crc": c_crc},
        },
    }
    dir_raw = json.dumps(directory, separators=(",", ":")).encode("utf-8")
    dir_packed = _deflate_raw(dir_raw)
    dir_offset = 64
    data_offset = (dir_offset + len(dir_packed) + 7) & ~7
    body = b"".join(payload_parts)
    file_length = data_offset + len(body)
    hdr_wo_crc = struct.pack(
        "<8sHHIQIIIIIIQI",
        b"PBX1\x00\x00\x00\x00", 1, 64, 0, n_cells, n_genes,
        dir_offset, len(dir_packed), len(dir_raw), zlib.crc32(dir_packed) & 0xFFFFFFFF,
        data_offset, file_length, min(file_length, data_offset),
    )
    path.write_bytes(hdr_wo_crc + struct.pack("<I", zlib.crc32(hdr_wo_crc) & 0xFFFFFFFF) + dir_packed + b"\x00" * (data_offset - dir_offset - len(dir_packed)) + body)
    return path


def _make_synth_counts(seed: int = 11, n_cells: int = 96, n_genes: int = 64):
    rng = np.random.default_rng(seed)
    base = rng.gamma(1.0, 1.0, n_genes); base /= base.sum()
    profiles = []
    for k in range(4):
        p = base.copy(); p[k * 12 : (k + 1) * 12] *= 14.0; p /= p.sum(); profiles.append(p)
    rows, clusters = [], []
    per = n_cells // 4
    for k in range(4):
        depths = rng.lognormal(np.log(700.0), 0.35, per)
        rows.append(sp.csr_matrix(rng.poisson(depths[:, None] * profiles[k][None, :]).astype(np.float32)))
        clusters.extend([f"type_{k}"] * per)
    X = sp.vstack(rows, format="csr")
    barcodes = [f"CELL_{i:04d}-1" for i in range(X.shape[0])]
    gene_names = [f"GENE_{g:03d}" for g in range(n_genes)]
    gene_names[5] = gene_names[4]
    gene_ids = [f"ENSG{g:08d}" for g in range(n_genes)]
    return X, barcodes, gene_names, gene_ids, clusters


def test_pbx_hardening_heldback_nan_categories_rint_oob_and_slice(tmp_path):
    try:
        from meniscus import PbxError, PbxReader, is_pbx_source, read_pbx
    except ImportError as exc:
        raise AssertionError("meniscus PBX v1 reader is unavailable") from None

    X, barcodes, gene_names, gene_ids, clusters = _make_synth_counts(n_cells=48, n_genes=48)
    X_frac = X.copy().astype(np.float32)
    X_frac.data[:4] = np.array([1.6, 2.4, 0.6, 3.5], dtype=np.float32)
    scores = np.linspace(0.0, 1.0, X.shape[0], dtype=np.float32)
    scores[0] = np.nan
    scores[7] = np.nan
    svg_cats = ["flat", "ring", "hotspot"]

    pbx_path = write_synthetic_pbx(
        tmp_path / "hardened.pbx", X_frac, barcodes=barcodes, gene_names=gene_names, gene_ids=gene_ids,
        clusters=clusters, extra_float_col=("quality_score", scores), svg_categories=svg_cats, include_held_back=True,
    )
    assert is_pbx_source("HTTPS://EXAMPLE.COM/DATA/SAMPLE.PBX?token=1")

    a = read_pbx(pbx_path)
    for hb in ("pseudotime", "flow", "branch", "fates", "fate_entropy", "cyclic_phase", "growth_rate"):
        assert hb not in a.obs.columns and f"X_{hb}" not in a.obsm
    assert (a.X - X_frac).nnz == 0
    a_rnd = read_pbx(pbx_path, round_counts=True)
    assert np.array_equal(a_rnd.X.data[:4], np.rint(np.array([1.6, 2.4, 0.6, 3.5], dtype=np.float32)))
    assert str(a.obs["cluster"].dtype) == "category"
    assert list(a.var["svg_category"].cat.categories) == svg_cats
    assert np.isnan(a.obs["quality_score"].iloc[0]) and np.isnan(a.obs["quality_score"].iloc[7])
    assert np.isnan(a.var["svg_qval"].iloc[0])
    sub = read_pbx(pbx_path, cell_indices=[5, 10, 15])
    assert list(sub.obs_names) == [barcodes[5], barcodes[10], barcodes[15]]
    assert np.allclose(sub.obs["n_umis"].to_numpy(), np.asarray(sub.X.sum(axis=1)).ravel())
    with PbxReader(pbx_path) as r:
        assert (r.read_counts_csr(force_gene_fallback=False) - r.read_counts_csr(force_gene_fallback=True)).nnz == 0

    raw = bytearray(pbx_path.read_bytes())
    trunc = tmp_path / "trunc.pbx"; trunc.write_bytes(bytes(raw[:40]))
    with pytest.raises(PbxError):
        read_pbx(trunc)
    oob = tmp_path / "oob.pbx"
    bad_hdr = bytearray(raw[:60])
    struct.pack_into("<I", bad_hdr, 44, 0xFFFFFF00)
    oob.write_bytes(bytes(bad_hdr) + struct.pack("<I", zlib.crc32(bad_hdr) & 0xFFFFFFFF) + bytes(raw[64:]))
    with pytest.raises(PbxError):
        read_pbx(oob)


def test_meniscus_pbx_bit_exact_and_gene_name_alignment(tmp_path):
    X, barcodes, gene_names, gene_ids, clusters = _make_synth_counts(n_cells=96, n_genes=64)
    pbx_path = write_synthetic_pbx(
        tmp_path / "sample.pbx", X, barcodes=barcodes, gene_names=gene_names, gene_ids=gene_ids, clusters=clusters
    )
    m_pbx = Meniscus(device="cpu", seed=0)
    try:
        r_pbx = m_pbx.fit_transform(pbx_path, materialize_clean=True)
    except Exception as exc:
        raise AssertionError(f"Meniscus.fit_transform did not ingest .pbx path: {exc}") from None

    adata_ref = meniscus.read_pbx(pbx_path)
    m_ref = Meniscus(device="cpu", seed=0)
    r_ref = m_ref.fit_transform(adata_ref.copy(), materialize_clean=True)

    assert np.array_equal(r_pbx.obsm["X_meniscus"], r_ref.obsm["X_meniscus"])
    assert np.array_equal(r_pbx.obs["meniscus_doublet_prob"].to_numpy(), r_ref.obs["meniscus_doublet_prob"].to_numpy())
    assert (r_pbx.layers["meniscus_clean"] - r_ref.layers["meniscus_clean"]).nnz == 0

    perm = np.arange(X.shape[1])[::-1]
    pbx_perm = write_synthetic_pbx(
        tmp_path / "perm.pbx", X[:, perm], barcodes=barcodes,
        gene_names=[gene_names[i] for i in perm], gene_ids=[gene_ids[i] for i in perm], clusters=clusters,
    )
    q_ref = m_ref.transform(adata_ref.copy())
    q_perm = m_pbx.transform(pbx_perm)
    assert np.array_equal(q_perm.obsm["X_meniscus"], q_ref.obsm["X_meniscus"])
    assert np.array_equal(m_pbx.denoise(pbx_perm, genes=np.arange(12)), m_ref.denoise(r_ref, genes=np.arange(12)))

    pbx_bad = write_synthetic_pbx(
        tmp_path / "disjoint.pbx", X, barcodes=barcodes,
        gene_names=[f"OTHER_{i}" for i in range(X.shape[1])],
        gene_ids=[f"OTHERID_{i}" for i in range(X.shape[1])],
    )
    with pytest.raises(ValueError, match="align genes"):
        m_pbx.transform(pbx_bad)


class _RangeHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            self.send_error(404); return
        data = pathlib.Path(path).read_bytes()
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            s0, s1 = rng[6:].split("-", 1)
            a = int(s0); b = min(len(data) - 1, int(s1)) if s1 else len(data) - 1
            chunk = data[a : b + 1]
            self.send_response(206); self.send_header("Content-Range", f"bytes {a}-{b}/{len(data)}")
            self.send_header("Content-Length", str(len(chunk))); self.end_headers(); self.wfile.write(chunk)
        else:
            self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def log_message(self, fmt, *args): pass


def test_pbx_http_range_errors_and_cli(tmp_path):
    try:
        from meniscus import PbxError, is_pbx_source, read_pbx
        from meniscus.cli import main as cli_main
    except ImportError as exc:
        raise AssertionError("meniscus PBX HTTP/CLI interface is unavailable") from None

    X, barcodes, gene_names, gene_ids, clusters = _make_synth_counts(seed=17, n_cells=64, n_genes=48)
    write_synthetic_pbx(tmp_path / "remote.pbx", X, barcodes=barcodes, gene_names=gene_names, gene_ids=gene_ids, clusters=clusters)

    handler = functools.partial(_RangeHandler, directory=str(tmp_path))
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"HTTP://127.0.0.1:{port}/remote.pbx"
        assert is_pbx_source(url)
        a_url = read_pbx(url)
        assert (a_url.X - X).nnz == 0
        with pytest.raises(PbxError):
            read_pbx(f"http://127.0.0.1:{port}/missing.pbx")
        out_h5ad = tmp_path / "cli_out.h5ad"
        assert cli_main([url, "--out", str(out_h5ad), "--device", "cpu", "--seed", "0", "--denoise"]) == 0
        res = ad.read_h5ad(out_h5ad)
        assert "X_meniscus" in res.obsm and "meniscus_clean" in res.layers and "meniscus_denoised" in res.layers
    finally:
        srv.shutdown(); srv.server_close()


def test_multisample_all_zero_lineage_guard():
    """Verify _fit_sample ignores an all-zero-count lineage cleanly instead of passing zero-mass rows into main."""
    from meniscus._ambient import _fit_sample

    G = 24
    # Lineage 0 has 12 normal droplets; lineage 1 has 12 all-zero droplets (many[1] >= 10, Y[1].sum() == 0).
    rng = np.random.default_rng(3)
    X0 = rng.poisson(3.0, size=(12, G)).astype(np.float32)
    rows_l, cols_l, vals_l = np.nonzero(X0)[0], np.nonzero(X0)[1], X0[X0 > 0]
    row_t = torch.as_tensor(rows_l, dtype=torch.long)
    col_t = torch.as_tensor(cols_l, dtype=torch.long)
    val_t = torch.as_tensor(vals_l, dtype=torch.float64)
    lineage = torch.cat([torch.zeros(12, dtype=torch.long), torch.ones(12, dtype=torch.long)])
    state = lineage.clone()
    weight = torch.ones(24, dtype=torch.float64)
    depth = torch.cat([torch.as_tensor(X0.sum(1), dtype=torch.float64), torch.ones(12, dtype=torch.float64)])
    theta = torch.full((G,), 10.0, dtype=torch.float64)

    try:
        out = _fit_sample(lambda: [(row_t, col_t, val_t)], lineage, state, weight, depth, theta, empties=None)
    except Exception as exc:
        raise AssertionError(f"_fit_sample crashed on all-zero-count lineage: {exc}") from None
    soup = torch.as_tensor(out["soup"], dtype=torch.float64)
    assert bool(torch.isfinite(soup).all()) and float(soup.min()) >= 0.0


def test_pbx_save_load_var_ids_and_duplicate_ref_guard(tmp_path):
    """Regressions for save/load var_ids_ persistence and duplicate reference gene_id rejection."""
    try:
        from meniscus import read_pbx
    except ImportError:
        raise AssertionError("meniscus PBX v1 reader is unavailable") from None

    X, barcodes, gene_names, gene_ids, clusters = _make_synth_counts(seed=19, n_cells=64, n_genes=48)
    # Give duplicate-symbol columns 4 and 5 strongly distinct expression so any silent swap changes Z
    X_lil = X.tolil()
    X_lil[:, 4] = 8.0
    X_lil[:, 5] = 0.0
    X_dist = X_lil.tocsr().astype(np.float32)

    ref_pbx = write_synthetic_pbx(
        tmp_path / "dup_ref.pbx", X_dist, barcodes=barcodes, gene_names=gene_names, gene_ids=gene_ids, clusters=clusters
    )
    perm = np.arange(X_dist.shape[1])[::-1]
    perm_pbx = write_synthetic_pbx(
        tmp_path / "dup_perm.pbx", X_dist[:, perm], barcodes=barcodes,
        gene_names=[gene_names[i] for i in perm], gene_ids=[gene_ids[i] for i in perm], clusters=clusters,
    )

    m = Meniscus(device="cpu", seed=0).fit(ref_pbx)
    ckpt = tmp_path / "m_v020.npz"
    m.save(ckpt)
    m2 = Meniscus.load(ckpt, device="cpu")
    z1 = m.transform(perm_pbx).obsm["X_meniscus"]
    z2 = m2.transform(perm_pbx).obsm["X_meniscus"]
    assert np.array_equal(z1, z2), f"save()/load() dropped var_ids_ and swapped duplicate-symbol genes (max diff={np.max(np.abs(z1 - z2))})"

    # Reference without unique gene_id (gene_ids=None -> duplicate gene_names) must reject bogus extra gene!
    ref_noid = write_synthetic_pbx(
        tmp_path / "ref_noid.pbx", X_dist, barcodes=barcodes, gene_names=gene_names, gene_ids=None, clusters=clusters
    )
    m_noid = Meniscus(device="cpu", seed=0).fit(ref_noid)
    bogus_ids = sorted(set(gene_names)) + ["BOGUS_EXTRA_GENE"]
    bogus_pbx = write_synthetic_pbx(
        tmp_path / "bogus.pbx", X_dist, barcodes=barcodes, gene_names=bogus_ids, gene_ids=bogus_ids, clusters=clusters
    )
    with pytest.raises(ValueError, match="align genes"):
        m_noid.transform(bogus_pbx)

    # denoise(h5ad_path) and denoise_iter(h5ad_path) must preserve obs['meniscus_ambient_fraction']!
    a_sub = m.fit_transform(read_pbx(ref_pbx), materialize_clean=False)
    a_sub.obs["meniscus_ambient_fraction"] = np.linspace(0.05, 0.85, a_sub.n_obs, dtype=np.float32)
    h5_p = tmp_path / "sub_amb.h5ad"
    a_sub.write_h5ad(h5_p)
    dn_mem = m.denoise(ad.read_h5ad(h5_p), genes=np.arange(12))
    dn_path = m.denoise(h5_p, genes=np.arange(12))
    assert np.array_equal(dn_mem, dn_path), f"denoise(h5ad_path) dropped ambient_fraction (max diff={np.max(np.abs(dn_mem - dn_path))})"
    it_mem = np.concatenate([chunk for _, _, chunk in m.denoise_iter(ad.read_h5ad(h5_p), genes=np.arange(12), axis="cells")], axis=0)
    it_path = np.concatenate([chunk for _, _, chunk in m.denoise_iter(h5_p, genes=np.arange(12), axis="cells")], axis=0)
    assert np.array_equal(it_mem, it_path)


def test_pbx_hostile_preallocation_and_complete_heldback_stripping(tmp_path, monkeypatch):
    """Regressions for pre-allocation bounds/CRC PbxError and complete held-back/rheon_* stripping (native & delegated)."""
    try:
        from meniscus import PbxError, PbxReader, read_pbx
    except ImportError:
        raise AssertionError("meniscus PBX v1 reader is unavailable") from None

    X, barcodes, gene_names, gene_ids, clusters = _make_synth_counts(seed=23, n_cells=32, n_genes=32)
    good = write_synthetic_pbx(tmp_path / "good.pbx", X, barcodes=barcodes, gene_names=gene_names, gene_ids=gene_ids, clusters=clusters)

    # Helper to patch JSON directory inside a valid .pbx file cleanly (recomputing header & dir CRCs!)
    def rewrite_dir(out_name: str, mut_fn, *, n_cells_override: int | None = None):
        raw_b = good.read_bytes()
        h = list(struct.unpack("<8sHHIQIIIIIIQII", raw_b[:64]))
        d_off, d_len, d_raw = h[6], h[7], h[8]
        data_off = h[10]
        body = raw_b[data_off:]
        d_obj = json.loads(zlib.decompress(raw_b[d_off : d_off + d_len], -15, d_raw))
        mut_fn(d_obj)
        new_raw = json.dumps(d_obj, separators=(",", ":")).encode("utf-8")
        new_packed = _deflate_raw(new_raw)
        new_data_off = (64 + len(new_packed) + 7) & ~7
        new_file_len = new_data_off + len(body)
        nc = h[4] if n_cells_override is None else n_cells_override
        hdr_wo = struct.pack(
            "<8sHHIQIIIIIIQI",
            h[0], h[1], h[2], h[3], nc, h[5],
            64, len(new_packed), len(new_raw), zlib.crc32(new_packed) & 0xFFFFFFFF,
            new_data_off, new_file_len, min(new_file_len, new_data_off),
        )
        p = tmp_path / out_name
        p.write_bytes(hdr_wo + struct.pack("<I", zlib.crc32(hdr_wo) & 0xFFFFFFFF) + new_packed + b"\x00" * (new_data_off - 64 - len(new_packed)) + body)
        return p

    # (1) Huge values = 10^12 + OOB offset MUST raise PbxError BEFORE allocating (zero MemoryError!)
    p_huge_v = rewrite_dir("huge_val.pbx", lambda d: (d["counts"]["cells"]["values"].__setitem__(0, 10**12), d["counts"]["cells"]["offset"].__setitem__(0, 0xFFFFFF00)))
    with pytest.raises(PbxError):
        read_pbx(p_huge_v)
    # (2) Huge n_cells = 10^12 MUST raise PbxError BEFORE allocating indptr!
    p_huge_n = rewrite_dir("huge_nc.pbx", lambda d: (d["counts"]["cells"]["start"].__setitem__(-1, 10**12), d["counts"]["cells"]["offset"].__setitem__(0, 0xFFFFFF00)), n_cells_override=10**12)
    with pytest.raises(PbxError):
        read_pbx(p_huge_n)
    # (3) Negative shard values MUST raise PbxError (never plain ValueError!)
    p_neg = rewrite_dir("neg_val.pbx", lambda d: d["counts"]["cells"]["values"].__setitem__(0, -5))
    with pytest.raises(PbxError):
        read_pbx(p_neg)
    # (4) Non-4-byte-aligned dictionary MUST raise PbxError!
    p_dict = rewrite_dir("bad_dict.pbx", lambda d: d["counts"].__setitem__("dictionary", base64.b64encode(b"123").decode("ascii")))
    with pytest.raises(PbxError):
        read_pbx(p_dict)
    # (5) OOB category code in to_dict() MUST raise PbxError (never IndexError!)
    p_cat = rewrite_dir("bad_cat.pbx", lambda d: [b.__setitem__("categories", ["only_one"]) for b in d["blocks"] if b["name"] == "cell/cluster"])
    with pytest.raises(PbxError):
        read_pbx(p_cat, as_anndata=False)
    # (6) Bare held-back blocks & cell/rheon_* without source stripped in native PbxReader + to_dict(cell_indices=...)!
    def add_bare_and_rheon(d):
        ref_blk = next(b for b in d["blocks"] if b["name"] == "cell/n_umis")
        for nm in ("flow", "branch", "fates", "cell/rheon_score"):
            b2 = dict(ref_blk); b2["name"] = nm; d["blocks"].append(b2)
        d["meta"]["flow"] = {"bad": 1}
    p_hb = rewrite_dir("bare_hb.pbx", add_bare_and_rheon)
    with PbxReader(p_hb) as r_hb:
        for nm in ("flow", "branch", "fates", "cell/rheon_score"):
            assert nm not in r_hb.blocks
        assert "flow" not in r_hb.meta
        d_sub = r_hb.to_dict(cell_indices=[0, 2, 4])
        assert d_sub["shape"] == (3, 32) and len(d_sub["barcodes"]) == 3
        assert np.allclose(d_sub["obs"]["n_umis"], np.asarray(d_sub["X"].sum(axis=1)).ravel())

    # (7) Delegated panbiota_atlas path strips obs rheon_*, obsm X_flow/X_fates/X_rheon_*, and uns['pbx']['flow']!
    import types
    import pandas as pd
    class _FakePbxFile:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def to_anndata(self):
            a = ad.AnnData(
                X=X.copy(),
                obs=pd.DataFrame({"rheon_pseudotime": np.zeros(32), "flow": np.zeros(32), "keep_me": np.ones(32)}, index=barcodes),
                var=pd.DataFrame({"gene_name": gene_names}, index=gene_ids),
                obsm={"X_flow": np.zeros((32, 2)), "X_fates": np.zeros((32, 2)), "X_rheon_flow": np.zeros((32, 2)), "spatial": np.ones((32, 2))},
            )
            a.uns["panbiota"] = {"accession": "SYNTH", "flow": {"bad": 1}}
            return a
    fake_mod = types.SimpleNamespace(open_pbx=lambda s: _FakePbxFile())
    monkeypatch.setitem(sys.modules, "panbiota_atlas", fake_mod)
    a_del = read_pbx(good)
    assert "keep_me" in a_del.obs.columns and "spatial" in a_del.obsm
    for bad_obs in ("rheon_pseudotime", "flow"):
        assert bad_obs not in a_del.obs.columns
    for bad_obsm in ("X_flow", "X_fates", "X_rheon_flow"):
        assert bad_obsm not in a_del.obsm
    assert "flow" not in a_del.uns.get("pbx", {}) and "flow" not in a_del.uns.get("panbiota", {})


def _write_custom_dir_pbx(path: Path, n_cells: int, n_genes: int, directory: dict, data_payload: bytes = b"") -> Path:
    """Write a syntactically valid CRC-32 PBX v1 header + custom JSON directory for hostile-input tests."""
    dir_raw = json.dumps(directory, separators=(",", ":")).encode("utf-8")
    co = zlib.compressobj(6, zlib.DEFLATED, -15)
    dir_packed = co.compress(dir_raw) + co.flush()
    dir_off = 64
    data_off = dir_off + len(dir_packed)
    file_len = data_off + len(data_payload)
    hdr_wo_crc = struct.pack(
        "<8sHHIQIIIIIIQI",
        b"PBX1\x00\x00\x00\x00",
        1, 64, 0,
        int(n_cells), int(n_genes),
        dir_off, len(dir_packed), len(dir_raw), zlib.crc32(dir_packed) & 0xFFFFFFFF,
        data_off, file_len, data_off,
    )
    hdr = hdr_wo_crc + struct.pack("<I", zlib.crc32(hdr_wo_crc) & 0xFFFFFFFF)
    path.write_bytes(hdr + dir_packed + data_payload)
    return path


def test_pbx_portal_stale_samek_x_meniscus_denoise_and_load_counts_false(tmp_path):
    """R2 Blocker-1 + load_counts=False: stale portal obsm['X_meniscus'] must never corrupt denoise/denoise_iter."""
    try:
        from meniscus import read_pbx
    except ImportError:
        raise AssertionError("meniscus PBX v1 reader is unavailable") from None

    rng = np.random.default_rng(71)
    n, g = 80, 48
    P = rng.gamma(1.5, 1.0, size=(3, g)); P /= P.sum(axis=1, keepdims=True)
    for k in range(3):
        P[k, k * 14 : (k + 1) * 14] *= 10.0
        P[k] /= P[k].sum()
    t_lbl = np.repeat(np.arange(3), [28, 26, 26])
    X = sp.csr_matrix(rng.poisson(900.0 * P[t_lbl]).astype(np.float32))
    gnames = [f"G{i}" for i in range(g)]
    gids = [f"ENSG{i:05d}" for i in range(g)]
    bcs = [f"BC{i:04d}" for i in range(n)]

    p_train = write_synthetic_pbx(tmp_path / "train.pbx", X, barcodes=bcs, gene_names=gnames, gene_ids=gids)
    m = Meniscus(device="cpu", seed=0)
    res = m.fit_transform(p_train, materialize_clean=False)
    K_star = int(m.K_star_)
    assert K_star >= 1

    stale_Z = rng.normal(loc=50.0, scale=10.0, size=(n, K_star)).astype(np.float32)
    X_other = sp.csr_matrix(rng.poisson(900.0 * P[(t_lbl + 1) % 3]).astype(np.float32))

    def _write_with_portal_latent(out_p: Path, X_mat: sp.csr_matrix, Z_portal: np.ndarray) -> Path:
        base_p = write_synthetic_pbx(tmp_path / f"_tmp_{out_p.name}", X_mat, barcodes=bcs, gene_names=gnames, gene_ids=gids)
        with open(base_p, "rb") as fh:
            raw_all = fh.read()
        hdr = struct.unpack("<8sHHIQIIIIIIQII", raw_all[:64])
        d_off, d_len, data_off = hdr[6], hdr[7], hdr[10]
        directory = json.loads(zlib.decompress(raw_all[d_off : d_off + d_len], -15))
        data_blob = bytearray(raw_all[data_off:])
        z_raw = np.ascontiguousarray(Z_portal, dtype="<f4").tobytes()
        co = zlib.compressobj(6, zlib.DEFLATED, -15)
        z_packed = co.compress(z_raw) + co.flush()
        blk_off = len(data_blob)
        data_blob.extend(z_packed)
        directory["blocks"].append({
            "name": "latent",
            "source": "X_meniscus",
            "offset": blk_off, "size": len(z_packed), "raw": len(z_raw),
            "codec": 2, "crc": zlib.crc32(z_packed) & 0xFFFFFFFF,
            "arrays": [{"name": "latent", "dtype": "f32", "shape": [int(Z_portal.shape[0]), int(Z_portal.shape[1])], "at": 0, "bytes": len(z_raw)}],
        })
        return _write_custom_dir_pbx(out_p, X_mat.shape[0], X_mat.shape[1], directory, bytes(data_blob))

    p_stale = _write_with_portal_latent(tmp_path / "train_stale.pbx", X, stale_Z)
    p_other = _write_with_portal_latent(tmp_path / "other_stale.pbx", X_other, stale_Z)

    ad_stale = read_pbx(p_stale)
    assert "X_meniscus" not in ad_stale.obsm and "X_latent" in ad_stale.obsm

    genes_sub = np.arange(12)
    mu_ref = m.denoise(res, genes=genes_sub)
    assert float(np.max(np.abs(m.denoise(p_stale, genes=genes_sub) - mu_ref))) == 0.0
    mu_it = np.vstack([blk for _, _, blk in m.denoise_iter(p_stale, genes=genes_sub)])
    assert float(np.max(np.abs(mu_it - mu_ref))) == 0.0
    with pytest.raises(KeyError, match="X_meniscus"):
        m.denoise(p_other, genes=genes_sub)

    import types
    calls = []
    class _FakePbxFile:
        def __init__(self, path_s):
            calls.append(path_s)
            self._a = read_pbx(Path(path_s), as_anndata=True)
            self.n_cells, self.n_genes = self._a.shape
            self.directory = {"counts": {"cells": {}}}
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def to_anndata(self):
            a = self._a.copy()
            a.obsm["X_meniscus"] = stale_Z.copy()
            return a

    fake_mod = types.ModuleType("panbiota_atlas")
    # Use PbxReader directly inside _FakePbxFile so we don't recurse into read_pbx!
    from meniscus import PbxReader as _PR
    class _FakePbxFile2:
        def __init__(self, path_s):
            calls.append(path_s)
            with _PR(path_s) as _r:
                self._a = _r.to_anndata()
            self.n_cells, self.n_genes = self._a.shape
            self.directory = {"counts": {"cells": {}}}
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def to_anndata(self):
            a = self._a.copy()
            a.obsm["X_meniscus"] = stale_Z.copy()
            return a
    fake_mod.open_pbx = lambda s: _FakePbxFile2(s)
    orig_mod = sys.modules.get("panbiota_atlas")
    try:
        sys.modules["panbiota_atlas"] = fake_mod
        calls.clear()
        ad_meta = read_pbx(p_stale, load_counts=False)
        assert ad_meta.X is None and len(calls) == 0, f"load_counts=False should skip delegation, got {len(calls)} calls"
        ad_del = read_pbx(p_stale)
        assert len(calls) == 1 and "X_meniscus" not in ad_del.obsm and "X_latent" in ad_del.obsm
        assert float(np.max(np.abs(m.denoise(p_stale, genes=genes_sub) - mu_ref))) == 0.0
        mu_it_d = np.vstack([blk for _, _, blk in m.denoise_iter(p_stale, genes=genes_sub)])
        assert float(np.max(np.abs(mu_it_d - mu_ref))) == 0.0
        with pytest.raises(KeyError, match="X_meniscus"):
            m.denoise(p_other, genes=genes_sub)
    finally:
        if orig_mod is None:
            sys.modules.pop("panbiota_atlas", None)
        else:
            sys.modules["panbiota_atlas"] = orig_mod


def test_pbx_hostile_fuzz_omitted_counts_huge_dims_and_corrupt_descriptors(tmp_path):
    """R2 Blocker-2 + fuzz: omitted counts with huge dims and corrupt JSON descriptors must all raise PbxError."""
    try:
        from meniscus import PbxError, PbxReader, read_pbx
    except ImportError:
        raise AssertionError("meniscus PBX v1 reader is unavailable") from None

    cases = [
        ("nocounts_nc_1e12", 10**12, 100, {"meta": {}, "blocks": []}),
        ("nocounts_ng_2e9", 100, 2 * 10**9, {"meta": {}, "blocks": []}),
        ("nocounts_nc_5e7", 5 * 10**7, 100, {"meta": {}, "blocks": []}),
        ("nocounts_ng_5e7", 100, 5 * 10**7, {"meta": {}, "blocks": []}),
        ("meta_not_dict", 4, 4, {"meta": [1, 2, 3], "blocks": []}),
        ("blocks_not_list", 4, 4, {"meta": {}, "blocks": {"bad": 1}}),
        ("block_missing_name", 4, 4, {"meta": {}, "blocks": [{"offset": 0}]}),
        ("counts_not_dict", 4, 4, {"meta": {}, "blocks": [], "counts": [1, 2]}),
        ("cells_not_dict", 4, 4, {"meta": {}, "blocks": [], "counts": {"dictionary": "", "cells": "bad"}}),
        ("cells_bad_codec", 4, 4, {"meta": {}, "blocks": [], "counts": {"dictionary": "", "cells": {"codec": "nope"}}}),
        ("genes_missing_dict", 4, 4, {"meta": {}, "blocks": [], "counts": {"dictionary": "", "genes": "bad"}}),
        ("block_arrays_not_list", 4, 4, {"meta": {}, "blocks": [{"name": "cell/x", "offset": 0, "size": 0, "raw": 0, "codec": 0, "crc": 0, "arrays": "bad"}]}),
        ("block_array_no_name", 4, 4, {"meta": {}, "blocks": [{"name": "cell/x", "offset": 0, "size": 0, "raw": 0, "codec": 0, "crc": 0, "arrays": [{"dtype": "f32"}]}]}),
        ("utf8_bad_count_no_name", 4, 4, {"meta": {}, "blocks": [{"name": "cell/barcode", "offset": 0, "size": 3, "raw": 3, "codec": 0, "crc": zlib.crc32(b"a\nb") & 0xFFFFFFFF, "arrays": [{"name": "v", "dtype": "utf8", "shape": [4], "at": 0, "bytes": 3}]}]}),
        ("svg_missing_keys", 4, 4, {"meta": {}, "blocks": [{"name": "gene/svg", "offset": 0, "size": 0, "raw": 0, "codec": 0, "crc": 0, "arrays": []}]}),
    ]
    for tag, nc, ng, d_obj in cases:
        payload = b"a\nb" if tag == "utf8_bad_count_no_name" else b""
        p = _write_custom_dir_pbx(tmp_path / f"{tag}.pbx", nc, ng, d_obj, payload)
        with pytest.raises(PbxError):
            read_pbx(p)
        with pytest.raises(PbxError):
            with PbxReader(p) as r:
                r.to_dict()
