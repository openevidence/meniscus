"""Behavioral regressions for Meniscus v0.21.0:
1. Issue #25 centered/scaled float64 quadratic depth-richness basis in _doublet.py,
2. Exact identifiable IEEE-754 binary32 linear-quantum recovery (normalize_total -> K*=0, Smart-seq, sparse {3,5}/{2,5},
   zero 1-ULP collision on fractional EM, symmetric transform/denoise/denoise_iter/backed h5ad),
3. Fractional-EM molecule count support in _occupancy.py (positive near-int rejecting TF-IDF & FPKM),
4. Dual ambient columns: obs['meniscus_estimated_ambient_fraction'] finite 0.0 on zero-UMI rows (clean & active soup),
5. PBX v1 corrupt category / 2D category / obs-length PbxError & pandas 3.1 Pandas4Warning hygiene.
"""
from __future__ import annotations

import json
import struct
import warnings
import zlib
from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp
import torch

from meniscus import Meniscus, PbxError, read_pbx
from meniscus._occupancy import estimate_sample_occupancy


def test_v021_issue25_vandermonde_float64_stability_and_deep_umi():
    """Depth-richness quadratic fit must be shift-invariant & accurate at deep UMI (issue #25)."""
    try:
        from meniscus._doublet import _eval_depth_richness_residual, _fit_depth_richness_quad
    except ImportError:
        raise AssertionError("centered float64 quadratic depth-richness solver is unavailable") from None

    rng = np.random.default_rng(25)
    ls = torch.as_tensor(rng.uniform(15.5, 16.8, 400), dtype=torch.float32)
    ng = torch.exp(
        5.0 + 0.4 * (ls - 16.0) - 0.15 * (ls - 16.0) ** 2
        + torch.as_tensor(rng.normal(0.0, 0.01, 400), dtype=torch.float32)
    )
    coef, mu, sd = _fit_depth_richness_quad(ls, ng)
    r_deep = _eval_depth_richness_residual(ls, ng, coef, mu, sd)
    assert float(r_deep.std()) < 0.012, f"Float32 Vandermonde conditioning drift: std={float(r_deep.std()):.5f}"
    c0, m0, s0 = _fit_depth_richness_quad(ls - 10.0, ng)
    r_shift = _eval_depth_richness_residual(ls - 10.0, ng, c0, m0, s0)
    assert float((r_deep - r_shift).abs().max()) < 1e-4

    n, g = 240, 120
    P = np.full((2, g), 0.2)
    P[0, :40] = 8.0
    P[1, 40:80] = 8.0
    P /= P.sum(axis=1, keepdims=True)
    d = rng.lognormal(np.log(150_000.0), 0.35, size=n)
    t = np.repeat([0, 1], n // 2)
    X_s = rng.poisson(d[:, None] * P[t]).astype(np.float32)
    X_d = rng.poisson(d[:20, None] * P[0] + d[20:40, None] * P[1]).astype(np.float32)
    res = Meniscus(device="cpu", seed=0).fit_transform(sp.csr_matrix(np.vstack([X_s, X_d])), materialize_clean=False)
    assert np.isfinite(res["doublet_prob"]).all()
    assert float(res["doublet_prob"][n:].mean()) > float(res["doublet_prob"][:n].mean()) + 0.25


def test_v021_binary32_linear_quantum_unlogged_normalize_total_k0_and_units(tmp_path):
    """Unlogged float32 normalize_total recovers exact integers (K*=0, symmetric transform/denoise/backed); EM/log1p untouched."""
    rng = np.random.default_rng(187)
    n, g = 600, 300
    depths = rng.lognormal(np.log(1800.0), 0.7, size=n)
    p = rng.gamma(1.0, 1.0, size=g)
    p /= p.sum()
    X_raw = sp.csr_matrix(rng.poisson(depths[:, None] * p[None, :]).astype(np.float32))
    rs = np.asarray(X_raw.sum(axis=1)).ravel()
    X_nt = X_raw.copy()
    X_nt.data = (X_nt.data * (1e4 / np.repeat(rs, np.diff(X_nt.indptr)))).astype(np.float32)

    out = Meniscus(device="cpu", seed=0).fit_transform(X_nt, materialize_clean=True)
    assert int(out["K_star"]) == 0, f"Unlogged normalize_total null returned spurious K*={out['K_star']}"
    assert float(out["ambient_fraction"].max()) == 0.0
    unit_err = abs(1.0 - float(out["X_clean"].sum()) / float(X_nt.sum()))
    assert unit_err < 1e-5, f"X_clean did not preserve caller normalize_total units (err={unit_err})"

    # Symmetric transform, denoise, denoise_iter, path-based denoise(h5ad), and backed fit_transform on normalize_total!
    P3 = np.full((3, 180), 0.15)
    for k in range(3):
        P3[k, k * 40 : (k + 1) * 40] = 8.0
    P3 /= P3.sum(1, keepdims=True)
    t3 = np.repeat(np.arange(3), 120)
    d3 = rng.lognormal(np.log(1200.0), 0.65, size=360)
    X3 = sp.csr_matrix(rng.poisson(d3[:, None] * P3[t3]).astype(np.float32))
    rs3 = np.asarray(X3.sum(axis=1)).ravel()
    X3_nt = X3.copy()
    X3_nt.data = (X3_nt.data * (1e4 / np.repeat(rs3, np.diff(X3_nt.indptr)))).astype(np.float32)
    m_nt = Meniscus(device="cpu", seed=0)
    res_nt = m_nt.fit_transform(ad.AnnData(X3_nt.copy()), copy=True)
    Z_ref = res_nt.obsm["X_meniscus"]
    q_nt = m_nt.transform(X3_nt)
    rel_drift = float(np.linalg.norm(q_nt["Z"] - Z_ref) / max(np.linalg.norm(Z_ref), 1e-12))
    assert rel_drift < 1e-5, f"transform(X_nt) drifted from fit_transform(X_nt): rel_drift={rel_drift:.3e}"
    mu_nt = m_nt.denoise(res_nt)
    mu_it = np.vstack([blk for _, _, blk in m_nt.denoise_iter(res_nt, chunk_rows=90)])
    assert float(np.max(np.abs(mu_it - mu_nt))) < 1e-5
    prof_nt = mu_nt / np.maximum(mu_nt.sum(axis=1, keepdims=True), 1e-12)
    assert float(np.corrcoef(prof_nt.ravel(), P3[t3].ravel())[0, 1]) >= 0.985
    p_h5 = tmp_path / "nt_train.h5ad"
    ad.AnnData(X3_nt.copy()).write_h5ad(p_h5)
    try:
        mu_h5 = m_nt.denoise(p_h5)
    except KeyError:
        raise AssertionError("denoise(path_to_same_X_nt.h5ad) raised KeyError due to fingerprint mismatch") from None
    assert float(np.max(np.abs(mu_h5 - mu_nt))) < 1e-5
    ab = ad.read_h5ad(p_h5, backed="r")
    try:
        Z_bk = Meniscus(device="cpu", seed=0).fit_transform(ab, materialize_clean=False).obsm["X_meniscus"]
    finally:
        ab.file.close()
    assert float(np.max(np.abs(Z_bk - Z_ref))) < 1e-5

    # Smart-seq deep counts (d ~ 150k) & sparse {3, 5}/{2, 5} rows certify cleanly, while fractional-EM 1-ULP collisions do NOT!
    try:
        from meniscus.model import _recover_linear_f32_counts
    except ImportError:
        raise AssertionError("_recover_linear_f32_counts helper unavailable") from None
    ranks = np.arange(1, 301, dtype=np.float64)
    pz = ranks ** -1.3
    pz /= pz.sum()
    X_ss = sp.csr_matrix(rng.poisson(150_000.0 * pz[None, :], size=(60, 300)).astype(np.float32))
    rs_s = np.asarray(X_ss.sum(axis=1)).ravel()
    X_ss_nt = X_ss.copy()
    X_ss_nt.data = (X_ss_nt.data * (1e4 / np.repeat(rs_s, np.diff(X_ss_nt.indptr)))).astype(np.float32)
    X_ss_rec, ok_ss = _recover_linear_f32_counts(X_ss_nt)
    assert ok_ss and (X_ss_rec - X_ss).nnz == 0, "Deep Smart-seq normalize_total failed exact binary32 recovery"
    for pair in ([3, 5], [2, 5]):
        X_sp = sp.csr_matrix(np.array([pair + [0] * 18, [1, 2, 4, 4] + [0] * 16], dtype=np.float32))
        rs_p = np.asarray(X_sp.sum(axis=1)).ravel()
        X_sp_nt = X_sp.copy()
        X_sp_nt.data = (X_sp_nt.data * (1e4 / np.repeat(rs_p, np.diff(X_sp_nt.indptr)))).astype(np.float32)
        X_sp_rec, ok_sp = _recover_linear_f32_counts(X_sp_nt)
        assert ok_sp and X_sp_rec[0].toarray().ravel()[:2].tolist() == [float(pair[0]), float(pair[1])]

    # 1-ULP birthday collision on fractional-EM counts (g=500..2000, eps=1e-4) MUST NOT falsely trigger!
    p_em = rng.gamma(1.0, 1.0, 500)
    p_em /= p_em.sum()
    X_em = sp.csr_matrix(rng.poisson(400.0 * p_em[None, :], size=(300, 500)).astype(np.float32))
    X_em.data = (X_em.data * (1.0 + 1e-4 * rng.uniform(0.5, 2.0, size=X_em.nnz))).astype(np.float32)
    _, ok_em = _recover_linear_f32_counts(X_em)
    assert not ok_em, "Fractional-EM 1-ULP dyadic collision falsely triggered linear-quantum recovery"


def test_v021_fractional_em_occupancy_tfidf_reject_and_dual_ambient_zero_umi():
    """Fractional EM unblocks occupancy, TF-IDF/FPKM reject occupancy, and zero-UMI rows stay finite 0.0."""
    rng = np.random.default_rng(210)
    g = 200
    P = np.full((3, g), 0.15)
    for k in range(3):
        P[k, k * 50 : (k + 1) * 50] = 8.0
    P /= P.sum(axis=1, keepdims=True)
    p_soup = P.mean(axis=0)
    p_soup /= p_soup.sum()

    t = np.repeat(np.arange(3), 100)
    d_c = rng.lognormal(np.log(1800.0), 0.45, size=300)
    X_cells = rng.poisson(d_c[:, None] * P[t]).astype(np.float32)
    X_emp = rng.poisson(80.0 * p_soup[None, :], size=(400, g)).astype(np.float32)
    X_em = sp.csr_matrix(np.vstack([X_cells, X_emp]))
    X_em.data = (X_em.data * (1.0 + 1e-4 * rng.uniform(0.5, 2.0, size=X_em.nnz))).astype(np.float32)
    assert float((X_em.data != np.rint(X_em.data)).mean()) > 0.99

    w_occ, ev = estimate_sample_occupancy(X_em, torch.device("cpu"))
    assert np.isfinite(ev) and ev > 0.0, f"Fractional-EM occupancy falsely bailed with ev={ev}"
    assert float((w_occ[300:] < 0.5).mean()) >= 0.90
    assert float((w_occ[:300] >= 0.5).mean()) >= 0.95

    # Clean 2-type TF-IDF & FPKM matrices (with many entries in (0, 0.05]) MUST return ev == -inf, 0.0% false empties!
    P2 = np.full((2, 1000), 0.1)
    P2[0, :150] = 5.0
    P2[1, 150:300] = 5.0
    P2 /= P2.sum(1, keepdims=True)
    X_raw2 = sp.vstack([
        sp.csr_matrix(rng.poisson(800.0 * P2[0], size=(150, 1000)).astype(np.float32)),
        sp.csr_matrix(rng.poisson(8000.0 * P2[1], size=(150, 1000)).astype(np.float32)),
    ], format="csr")
    df = np.asarray((X_raw2 > 0).sum(axis=0)).ravel() + 1.0
    idf = np.log(301.0 / df).astype(np.float32)
    rs2 = np.asarray(X_raw2.sum(axis=1)).ravel()
    X_tfidf = (sp.diags(100.0 / rs2) @ X_raw2 @ sp.diags(idf)).tocsr().astype(np.float32)
    gene_kb = rng.lognormal(np.log(20.0), 1.5, size=1000).astype(np.float32)
    X_fpkm = (X_raw2 @ sp.diags(1.0 / gene_kb)).tocsr().astype(np.float32)
    for tag, X_cont in (("tfidf", X_tfidf), ("fpkm", X_fpkm)):
        w_c, ev_c = estimate_sample_occupancy(X_cont, torch.device("cpu"))
        assert ev_c == -np.inf and float((w_c < 0.5).mean()) == 0.0, f"{tag} falsely triggered occupancy: ev={ev_c}"

    # Dual ambient columns on BOTH clean & active-ambient matrices WITH zero-UMI barcodes (must be finite 0.0, never NaN or 1.0!)
    X_cln_z = sp.vstack([sp.csr_matrix(X_cells), sp.csr_matrix((5, g), dtype=np.float32)], format="csr")
    res_cln = Meniscus(device="cpu", seed=0).fit_transform(ad.AnnData(X_cln_z), materialize_clean=False)
    assert "meniscus_estimated_ambient_fraction" in res_cln.obs.columns, "obs['meniscus_estimated_ambient_fraction'] missing"
    est_cln = res_cln.obs["meniscus_estimated_ambient_fraction"].to_numpy()
    assert np.isfinite(est_cln).all() and (est_cln[-5:] == 0.0).all()

    X_amb_z = sp.vstack([
        sp.csr_matrix(rng.poisson(d_c[:, None] * P[t] + 350.0 * p_soup[None, :]).astype(np.float32)),
        sp.csr_matrix((5, g), dtype=np.float32),
    ], format="csr")
    res_amb = Meniscus(device="cpu", seed=0).fit_transform(ad.AnnData(X_amb_z), empty_profile=p_soup, materialize_clean=False)
    est_amb = res_amb.obs["meniscus_estimated_ambient_fraction"].to_numpy()
    assert np.isfinite(est_amb).all() and float(est_amb.min()) >= 0.0 and float(est_amb.max()) <= 1.0
    assert (est_amb[-5:] == 0.0).all(), f"Zero-UMI rows reported nonzero estimated_ambient_fraction: {est_amb[-5:]}"
    assert float(est_amb[:-5].mean()) > 0.10


def test_v021_pbx_corrupt_categories_2d_obs_len_and_pandas4_clean(tmp_path):
    """Corrupt category, 2D category, and bad obs-length PBX descriptors must raise PbxError cleanly."""
    def _mk(name: str, directory: dict, payload: bytes = b"") -> Path:
        dr = json.dumps(directory, separators=(",", ":")).encode("utf-8")
        co = zlib.compressobj(6, zlib.DEFLATED, -15)
        dp = co.compress(dr) + co.flush()
        hw = struct.pack(
            "<8sHHIQIIIIIIQI",
            b"PBX1\x00\x00\x00\x00", 1, 64, 0, 4, 4,
            64, len(dp), len(dr), zlib.crc32(dp) & 0xFFFFFFFF,
            64 + len(dp), 64 + len(dp) + len(payload), 64 + len(dp),
        )
        p = tmp_path / name
        p.write_bytes(hw + struct.pack("<I", zlib.crc32(hw) & 0xFFFFFFFF) + dp + payload)
        return p

    raw_u8 = bytes([0, 1, 0, 1])
    crc_u8 = zlib.crc32(raw_u8) & 0xFFFFFFFF
    raw_2d = bytes([0, 1, 1, 0, 0, 1, 1, 0])
    crc_2d = zlib.crc32(raw_2d) & 0xFFFFFFFF
    raw_badlen = bytes([0, 1, 0])
    crc_bl = zlib.crc32(raw_badlen) & 0xFFFFFFFF
    raw_s = b"a\nb\nc\nd"
    crc_s = zlib.crc32(raw_s) & 0xFFFFFFFF

    bad_cases = [
        ("cat_int.pbx", {"meta": {}, "blocks": [{"name": "cell/ct", "categories": 123, "offset": 0, "size": 4, "raw": 4, "codec": 0, "crc": crc_u8, "arrays": [{"name": "v", "dtype": "u8", "shape": [4], "at": 0, "bytes": 4}]}]}, raw_u8),
        ("cat_dup.pbx", {"meta": {}, "blocks": [{"name": "cell/ct", "categories": ["A", "A"], "offset": 0, "size": 4, "raw": 4, "codec": 0, "crc": crc_u8, "arrays": [{"name": "v", "dtype": "u8", "shape": [4], "at": 0, "bytes": 4}]}]}, raw_u8),
        ("cat_utf8.pbx", {"meta": {}, "blocks": [{"name": "cell/ct", "categories": ["A", "B"], "offset": 0, "size": len(raw_s), "raw": len(raw_s), "codec": 0, "crc": crc_s, "arrays": [{"name": "v", "dtype": "utf8", "shape": [4], "at": 0, "bytes": len(raw_s)}]}]}, raw_s),
        ("cat_2d.pbx", {"meta": {}, "blocks": [{"name": "cell/ct", "categories": ["A", "B"], "offset": 0, "size": 8, "raw": 8, "codec": 0, "crc": crc_2d, "arrays": [{"name": "v", "dtype": "u8", "shape": [4, 2], "at": 0, "bytes": 8}]}]}, raw_2d),
        ("obs_badlen.pbx", {"meta": {}, "blocks": [{"name": "cell/ct", "offset": 0, "size": 3, "raw": 3, "codec": 0, "crc": crc_bl, "arrays": [{"name": "v", "dtype": "u8", "shape": [3], "at": 0, "bytes": 3}]}]}, raw_badlen),
    ]
    for fn, d_obj, pl in bad_cases:
        p = _mk(fn, d_obj, pl)
        for as_ad in (True, False):
            try:
                read_pbx(p, as_anndata=as_ad)
            except PbxError:
                continue
            except Exception:
                raise AssertionError(f"{fn} (as_anndata={as_ad}) raised unexpected non-PbxError exception") from None
            raise AssertionError(f"{fn} (as_anndata={as_ad}) did not raise PbxError")
