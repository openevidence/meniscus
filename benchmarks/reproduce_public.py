#!/usr/bin/env python3
"""Self-contained public reproducibility & verification suite for Meniscus (meniscus-sc).

Runs end-to-end on synthetic scRNA-seq cohorts with zero private paths and zero mandatory downloads (optional `--public-10x` downloads the official
10x Genomics `hgmm_1k_v3` human-mouse barnyard dataset directly from 10x Genomics CDN).

Works both with `pip install 'meniscus-sc[anndata]'` and with a bare `pip install meniscus-sc`
install (pure NumPy/SciPy sparse path when `anndata` is not installed).

Usage:
    # Fast self-contained verification (~25-45 s on CPU):
    python3 benchmarks/reproduce_public.py --quick --device cpu

    # Optional real public 10x Genomics barnyard verification (~3-4 min on CPU, <30 s on GPU):
    python3 benchmarks/reproduce_public.py --public-10x --data-dir ./meniscus_public_data --device auto
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
import urllib.request
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.stats import rankdata

import meniscus
from meniscus import Meniscus

try:
    import anndata as ad  # type: ignore[import-not-found]
    HAS_ANNDATA = True
except ImportError:
    ad = None
    HAS_ANNDATA = False

HGMM_1K_V3_FILTERED_URL = (
    "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/hgmm_1k_v3/"
    "hgmm_1k_v3_filtered_feature_bc_matrix.h5"
)
HGMM_1K_V3_RAW_URL = (
    "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/hgmm_1k_v3/"
    "hgmm_1k_v3_raw_feature_bc_matrix.h5"
)


def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(s, method="average")
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    tp = np.cumsum(y_sorted, dtype=np.float64)
    distinct = np.r_[np.flatnonzero(np.diff(s_sorted)), s_sorted.size - 1]
    prec = tp[distinct] / (distinct + 1.0)
    rec = tp[distinct] / float(n_pos)
    return float(np.sum((rec - np.r_[0.0, rec[:-1]]) * prec))


def linear_depth_auroc(Z: np.ndarray, depth: np.ndarray) -> float:
    if Z.shape[1] == 0:
        return 0.5
    y = (depth >= np.median(depth)).astype(int)
    half = Z.shape[0] // 2
    if len(np.unique(y[half:])) < 2:
        return 0.5
    A = np.column_stack([np.ones(half), Z[:half]])
    w, *_ = np.linalg.lstsq(A, y[:half].astype(np.float64), rcond=None)
    pred = np.column_stack([np.ones(Z.shape[0] - half), Z[half:]]) @ w
    return auroc(y[half:], pred)


def _make_null_matrix(
    n_cells: int, n_genes: int, mean_umi: float, depth_sigma: float, theta: float | None, seed: int
) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    p = rng.gamma(0.7, 1.0, size=n_genes)
    p /= p.sum()
    L = rng.lognormal(np.log(mean_umi), depth_sigma, size=n_cells) if depth_sigma > 0 else np.full(n_cells, mean_umi)
    mu = L[:, None] * p[None, :]
    if theta is None:
        X = rng.poisson(mu).astype(np.float32)
    else:
        X = rng.poisson(rng.gamma(theta, mu / theta)).astype(np.float32)
    return sp.csr_matrix(X)


def _make_planted_cohort(
    n_cells: int = 180,
    n_genes: int = 90,
    n_types: int = 3,
    n_mark: int = 12,
    soup_frac: float = 0.08,
    dbl_frac: float = 0.08,
    depth_sigma: float = 0.35,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    base = rng.gamma(1.2, 1.0, size=n_genes) * 0.25
    profiles = np.tile(base, (n_types, 1))
    marker_idx = np.zeros((n_types, n_mark), dtype=int)
    for t in range(n_types):
        sl = slice(t * n_mark, (t + 1) * n_mark)
        marker_idx[t] = np.arange(t * n_mark, (t + 1) * n_mark)
        profiles[:, sl] = 0.0
        profiles[t, sl] = rng.gamma(2.5, 2.0, size=n_mark) + 3.0
    profiles /= profiles.sum(axis=1, keepdims=True)

    n_dbl = int(round(n_cells * dbl_frac))
    n_sng = n_cells - n_dbl
    labels = rng.integers(0, n_types, size=n_sng)
    L_sng = rng.lognormal(np.log(1800.0), depth_sigma, size=n_sng) if depth_sigma > 0 else np.full(n_sng, 1800.0)
    X_sng = rng.poisson(L_sng[:, None] * profiles[labels]).astype(np.float32)

    if n_dbl > 0:
        t1 = rng.integers(0, n_types, size=n_dbl)
        t2 = (t1 + rng.integers(1, n_types, size=n_dbl)) % n_types
        L1 = rng.lognormal(np.log(1800.0), max(depth_sigma, 0.05), size=n_dbl)
        L2 = rng.lognormal(np.log(1800.0), max(depth_sigma, 0.05), size=n_dbl)
        X_dbl = (rng.poisson(L1[:, None] * profiles[t1]) + rng.poisson(L2[:, None] * profiles[t2])).astype(np.float32)
        X_nat = np.vstack([X_sng, X_dbl])
    else:
        X_nat = X_sng

    is_dbl = np.concatenate([np.zeros(n_sng, dtype=bool), np.ones(n_dbl, dtype=bool)])
    cell_type = np.concatenate([labels, np.full(n_dbl, -1, dtype=int)])

    p_soup = profiles.mean(axis=0)
    p_soup /= p_soup.sum()
    if soup_frac > 0:
        lam_s = (soup_frac / (1.0 - soup_frac)) * float(X_nat.sum(axis=1).mean())
        X_soup = rng.poisson(lam_s * p_soup[None, :], size=X_nat.shape).astype(np.float32)
    else:
        X_soup = np.zeros_like(X_nat)

    X_obs = sp.csr_matrix(X_nat + X_soup)
    L_emp = rng.lognormal(np.log(80.0), 0.25, size=400)
    X_emp = sp.csr_matrix(rng.poisson(L_emp[:, None] * p_soup[None, :]).astype(np.float32))
    batch = np.array([f"B{i % 2}" for i in range(n_cells)])
    return {
        "X_obs": X_obs,
        "X_nat": X_nat,
        "X_emp": X_emp,
        "is_dbl": is_dbl,
        "cell_type": cell_type,
        "marker_idx": marker_idx,
        "batch": batch,
    }


def _eval_marker_cleanup(X_raw: np.ndarray, X_nat: np.ndarray, X_cln: np.ndarray, cell_type: np.ndarray, marker_idx: np.ndarray) -> tuple[float, float]:
    off_raw = off_cln = on_raw = on_cln = 0.0
    n_types = marker_idx.shape[0]
    for t in range(n_types):
        rows = np.flatnonzero(cell_type == t)
        on_cols = marker_idx[t]
        off_cols = np.concatenate([marker_idx[o] for o in range(n_types) if o != t])
        nat_b = X_nat[np.ix_(rows, on_cols)]
        cln_b = X_cln[np.ix_(rows, on_cols)]
        on_raw += float(nat_b.sum())
        on_cln += float(np.minimum(cln_b, nat_b).sum())
        off_raw += float(X_raw[np.ix_(rows, off_cols)].sum())
        off_cln += float(X_cln[np.ix_(rows, off_cols)].sum())
    return (
        round(100.0 * (1.0 - off_cln / max(off_raw, 1.0)), 2),
        round(100.0 * (on_cln / max(on_raw, 1.0)), 2),
    )


def run_quick(device: str, n_threads: int) -> dict[str, Any]:
    t_start = time.perf_counter()
    failures: list[str] = []
    report: dict[str, Any] = {
        "meniscus_version": meniscus.__version__,
        "device": device,
        "n_threads": n_threads,
        "has_anndata": HAS_ANNDATA,
        "null_controls": {},
        "planted_recovery": {},
        "contracts_and_invariances": {},
        "diagnostic_probes": {},
    }

    print(f"=== Meniscus v{meniscus.__version__} Public Reproducibility Suite (device={device}, n_threads={n_threads}, anndata={HAS_ANNDATA}) ===", flush=True)

    # 1. Null controls (zero cell types, zero ambient, zero doublets)
    null_specs = [
        ("poisson_hom_300x300", _make_null_matrix(300, 300, 1200.0, 0.0, None, 101)),
        ("poisson_depth_grad_300x300", _make_null_matrix(300, 300, 1200.0, 0.5, None, 102)),
        ("nb_theta5_300x300", _make_null_matrix(300, 300, 1200.0, 0.3, 5.0, 103)),
    ]
    X_grad = null_specs[1][1]
    rs = np.asarray(X_grad.sum(axis=1)).ravel()
    X_nt = (sp.diags(1e4 / np.maximum(rs, 1.0)) @ X_grad).tocsr().astype(np.float32)
    X_log = X_nt.copy()
    X_log.data = np.log1p(X_log.data).astype(np.float32)
    X_bin = X_grad.copy()
    X_bin.data = np.ones_like(X_bin.data, dtype=np.float32)
    null_specs.extend([
        ("unlogged_normalize_total", X_nt),
        ("log1p_normalize_total", X_log),
        ("binary_01", X_bin),
    ])

    for name, Xm in null_specs:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = Meniscus(device=device, seed=0, n_threads=n_threads).fit_transform(Xm)
        rec = {
            "K_star": int(out["K_star"]),
            "n_doublets": int(out["predicted_doublet"].sum()),
            "max_ambient": round(float(out["ambient_fraction"].max()), 6),
            "false_empty_n": int(out["is_empty"].sum()),
        }
        report["null_controls"][name] = rec
        if name in ("poisson_hom_300x300", "poisson_depth_grad_300x300", "nb_theta5_300x300", "unlogged_normalize_total"):
            if rec["K_star"] != 0 or rec["n_doublets"] != 0 or rec["max_ambient"] > 0.0:
                failures.append(f"Null control {name} failed: {rec}")
        else:
            if rec["max_ambient"] > 0.0:
                failures.append(f"Non-raw null {name} edited counts: {rec}")
    print(f"  [1/4 Null Controls] {len(null_specs)} checked | failures={len(failures)}", flush=True)

    # 2. Planted recovery: 3 types + 8% ambient + 8% doublets (with empties & de novo)
    coh = _make_planted_cohort(n_cells=180, n_genes=90, soup_frac=0.08, dbl_frac=0.08, depth_sigma=0.35, seed=42)
    m_em = Meniscus(device=device, seed=0, n_threads=n_threads)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res_em = m_em.fit_transform(coh["X_obs"], empty_adata=coh["X_emp"])
        res_dn = Meniscus(device=device, seed=0, n_threads=n_threads).fit_transform(coh["X_obs"])

    scores = np.asarray(res_em["doublet_log_bf"], dtype=np.float64)
    preds = np.asarray(res_em["predicted_doublet"], dtype=bool)
    y_dbl = coh["is_dbl"]
    tp = int((preds & y_dbl).sum())
    fp = int((preds & ~y_dbl).sum())
    fn = int((~preds & y_dbl).sum())
    dbl_f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    dbl_auroc = auroc(y_dbl, scores)
    dbl_auprc = auprc(y_dbl, scores)

    X_raw_d = coh["X_obs"].toarray()
    off_em, on_em = _eval_marker_cleanup(X_raw_d, coh["X_nat"], res_em["X_clean"].toarray(), coh["cell_type"], coh["marker_idx"])
    off_dn, on_dn = _eval_marker_cleanup(X_raw_d, coh["X_nat"], res_dn["X_clean"].toarray(), coh["cell_type"], coh["marker_idx"])

    # 3x binomial thinning depth invariance
    rng_th = np.random.default_rng(7)
    X_th = coh["X_nat"].copy()
    thin_rows = np.arange(0, X_th.shape[0], 2)
    X_th[thin_rows] = rng_th.binomial(np.round(X_th[thin_rows]).astype(np.int64), 1.0 / 3.0).astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Z_th = Meniscus(device=device, seed=0, n_threads=n_threads).fit_embed(sp.csr_matrix(X_th))
    depth_auroc = linear_depth_auroc(Z_th, X_th.sum(axis=1))

    report["planted_recovery"] = {
        "K_star": int(res_em["K_star"]),
        "doublet_auroc": round(dbl_auroc, 4),
        "doublet_auprc": round(dbl_auprc, 4),
        "doublet_f1": round(dbl_f1, 4),
        "ambient_empty_off_removed_pct": off_em,
        "ambient_empty_on_retained_pct": on_em,
        "ambient_denovo_off_removed_pct": off_dn,
        "ambient_denovo_on_retained_pct": on_dn,
        "thinning_3x_linear_depth_auroc": round(depth_auroc, 4),
    }
    if dbl_auroc < 0.90 or off_em < 80.0 or on_em < 98.0:
        failures.append(f"Planted recovery below bar: {report['planted_recovery']}")
    print(f"  [2/4 Planted Recovery] {report['planted_recovery']}", flush=True)

    # 3. Contracts & invariances: determinism, transform zero-drift, save/load, round_counts, AnnData h5ad round-trip
    Z_fit = np.asarray(res_em["Z"], dtype=np.float64)
    Z_tr = np.asarray(m_em.transform(coh["X_obs"])["Z"], dtype=np.float64)
    rel_drift = float(np.linalg.norm(Z_tr - Z_fit) / max(np.linalg.norm(Z_fit), 1e-12))

    res_rep = Meniscus(device=device, seed=0, n_threads=n_threads).fit_transform(coh["X_obs"], empty_adata=coh["X_emp"])
    same_seed_z = float(np.max(np.abs(res_rep["Z"] - res_em["Z"])))
    same_seed_flips = int(np.sum(res_rep["predicted_doublet"] != res_em["predicted_doublet"]))

    res_rc = Meniscus(device=device, seed=0, n_threads=n_threads).fit_transform(coh["X_obs"], empty_adata=coh["X_emp"], round_counts=True)
    rc_is_int = bool(np.issubdtype(res_rc["X_clean"].dtype, np.integer))

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "meniscus_model.npz"
        m_em.save(ckpt)
        m_ld = Meniscus.load(ckpt, device=device)
        Z_ld = np.asarray(m_ld.transform(coh["X_obs"])["Z"], dtype=np.float64)
        save_load_diff = float(np.max(np.abs(Z_ld - Z_tr)))

        h5ad_drift = None
        if HAS_ANNDATA:
            a = ad.AnnData(X=coh["X_obs"])
            a.obs["batch"] = coh["batch"]
            m_ad = Meniscus(device=device, seed=0, n_threads=n_threads)
            a_out = m_ad.fit_transform(a.copy(), batch_key="batch")
            a_out.uns["meniscus_model"] = m_ad.to_arrays()
            p_h5 = Path(td) / "roundtrip.h5ad"
            a_out.write_h5ad(p_h5)
            a_re = ad.read_h5ad(p_h5)
            m_re = Meniscus.from_arrays(a_re.uns["meniscus_model"], device=device)
            Z_q1 = np.asarray(m_ad.transform(a[:20].copy()).obsm["X_meniscus"])
            Z_q2 = np.asarray(m_re.transform(a[:20].copy()).obsm["X_meniscus"])
            h5ad_drift = float(np.max(np.abs(Z_q1 - Z_q2)))

    # Row & column permutation check on fit_embed (fast & exact)
    rng_p = np.random.default_rng(123)
    rp = rng_p.permutation(coh["X_obs"].shape[0])
    cp = rng_p.permutation(coh["X_obs"].shape[1])
    Z_e0 = Meniscus(device=device, seed=0, n_threads=n_threads).fit_embed(coh["X_obs"])
    Z_ep = Meniscus(device=device, seed=0, n_threads=n_threads).fit_embed(coh["X_obs"][rp][:, cp])
    perm_k_match = Z_e0.shape[1] == Z_ep.shape[1]

    report["contracts_and_invariances"] = {
        "transform_rel_drift": rel_drift,
        "save_load_max_abs_diff": save_load_diff,
        "same_seed_z_diff": same_seed_z,
        "same_seed_doublet_flips": same_seed_flips,
        "round_counts_is_integer": rc_is_int,
        "anndata_uns_h5ad_model_drift": h5ad_drift,
        "row_col_perm_K_match": perm_k_match,
    }
    if rel_drift > 1e-4 or save_load_diff > 1e-5 or same_seed_z > 0.0 or same_seed_flips != 0 or not rc_is_int:
        failures.append(f"Contract failure: {report['contracts_and_invariances']}")
    if h5ad_drift is not None and h5ad_drift > 1e-5:
        failures.append(f"AnnData uns model round-trip drift too high: {h5ad_drift}")
    print(f"  [3/4 Contracts & Invariances] {report['contracts_and_invariances']}", flush=True)

    # 4. Honest boundary probes (diagnostic; do not gate exit code)
    # 4a. Narrow-depth (sigma=0.0) 10% soup with exact empty droplets
    coh_flat = _make_planted_cohort(n_cells=180, n_genes=90, soup_frac=0.10, dbl_frac=0.0, depth_sigma=0.0, seed=42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res_flat = Meniscus(device=device, seed=0, n_threads=n_threads).fit_transform(coh_flat["X_obs"], empty_adata=coh_flat["X_emp"])
    flat_off, flat_on = _eval_marker_cleanup(coh_flat["X_obs"].toarray(), coh_flat["X_nat"], res_flat["X_clean"].toarray(), coh_flat["cell_type"], coh_flat["marker_idx"])
    report["diagnostic_probes"]["equal_depth_sigma0_10pct_soup_with_empties"] = {
        "off_removed_pct": flat_off,
        "on_retained_pct": flat_on,
    }
    print(f"  [4/4 Diagnostic Probes] equal_depth_10pct_soup_removed={flat_off}% (vs {off_em}% at sigma=0.35)", flush=True)

    report["wall_seconds"] = round(time.perf_counter() - t_start, 2)
    report["failures"] = failures
    report["passed"] = len(failures) == 0
    print(f"=== Quick Suite {'PASSED' if report['passed'] else 'FAILED'} in {report['wall_seconds']:.2f}s ===", flush=True)
    return report


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "meniscus-reproduce-public/1.0"})
    print(f"  [download] {url} -> {dest}", flush=True)
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.replace(dest)
    return dest


def run_public_10x(data_dir: Path, device: str, n_threads: int | None) -> dict[str, Any]:
    if not HAS_ANNDATA:
        raise SystemExit("--public-10x requires optional dependencies: pip install 'meniscus-sc[anndata]'")
    import h5py  # type: ignore[import-not-found]

    t0 = time.perf_counter()
    filt_p = _download(HGMM_1K_V3_FILTERED_URL, data_dir / "hgmm_1k_v3_filtered_feature_bc_matrix.h5")
    raw_p = _download(HGMM_1K_V3_RAW_URL, data_dir / "hgmm_1k_v3_raw_feature_bc_matrix.h5")

    def read_h5(path: Path) -> Any:
        with h5py.File(path, "r") as f:
            g = f["matrix"]
            shape = tuple(int(x) for x in g["shape"][:])
            X = sp.csc_matrix((g["data"][:].astype(np.float32), g["indices"][:], g["indptr"][:]), shape=shape).T.tocsr()
            bcs = [b.decode() if isinstance(b, bytes) else str(b) for b in g["barcodes"][:]]
            ft = g["features"]
            gids = [b.decode() if isinstance(b, bytes) else str(b) for b in ft["id"][:]]
            gens = [b.decode() if isinstance(b, bytes) else str(b) for b in ft["genome"][:]]
        a = ad.AnnData(X=X)
        a.obs_names = bcs
        a.var_names = gids
        a.var["gene_id"] = gids
        a.var["genome"] = gens
        return a

    filt_ad = read_h5(filt_p)
    raw_ad = read_h5(raw_p)
    filt_set = set(filt_ad.obs_names)
    umis = np.asarray(raw_ad.X.sum(axis=1)).ravel()
    emp_mask = np.array([b not in filt_set for b in raw_ad.obs_names]) & (umis >= 10) & (umis <= 100)
    emp_ad = raw_ad[np.flatnonzero(emp_mask)[:20000]].copy()

    res_em = Meniscus(device=device, seed=0, n_threads=n_threads).fit_transform(filt_ad.copy(), empty_adata=emp_ad)
    genomes = np.asarray(filt_ad.var["genome"].astype(str))
    ug = sorted(g for g in np.unique(genomes) if g)
    g0, g1 = genomes == ug[0], genomes == ug[1]
    Xr, Xc = filt_ad.X.tocsr(), sp.csr_matrix(res_em.layers["meniscus_clean"])
    r0 = np.asarray(Xr[:, g0].sum(axis=1)).ravel()
    r1 = np.asarray(Xr[:, g1].sum(axis=1)).ravel()
    tot = np.maximum(r0 + r1, 1.0)
    pure0, pure1 = (r0 / tot) >= 0.90, (r1 / tot) >= 0.90
    c0 = np.asarray(Xc[:, g0].sum(axis=1)).ravel()
    c1 = np.asarray(Xc[:, g1].sum(axis=1)).ravel()
    off_rem = 100.0 * (1.0 - float(c1[pure0].sum() + c0[pure1].sum()) / max(float(r1[pure0].sum() + r0[pure1].sum()), 1.0))
    on_ret = 100.0 * float(c0[pure0].sum() + c1[pure1].sum()) / max(float(r0[pure0].sum() + r1[pure1].sum()), 1.0)
    out = {
        "dataset": "10x_hgmm_1k_v3",
        "n_cells": int(filt_ad.n_obs),
        "n_genes": int(filt_ad.n_vars),
        "K_star": int(res_em.uns["meniscus"]["K_star"]),
        "cross_species_removed_pct": round(off_rem, 2),
        "own_species_retained_pct": round(on_ret, 2),
        "called_doublets": int(res_em.obs["meniscus_predicted_doublet"].sum()),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "passed": off_rem >= 70.0 and on_ret >= 98.0,
    }
    print(f"  [Public 10x hgmm_1k_v3] {out}", flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Self-contained public reproduction suite for meniscus-sc.")
    parser.add_argument("--quick", action="store_true", help="Run fast self-contained synthetic verification (default).")
    parser.add_argument("--public-10x", action="store_true", help="Also download & verify official 10x hgmm_1k_v3 barnyard.")
    parser.add_argument("--data-dir", type=Path, default=Path("./meniscus_public_data"), help="Cache dir for --public-10x.")
    parser.add_argument("--device", default="auto", help="Compute device: auto, cpu, or cuda.")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads for quick suite (default: 1 to avoid small-N OpenMP thrash).")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save JSON results.")
    args = parser.parse_args()

    summary: dict[str, Any] = {}
    quick_res = run_quick(device=args.device, n_threads=args.threads)
    summary["quick"] = quick_res
    passed = bool(quick_res["passed"])

    if args.public_10x:
        pub_res = run_public_10x(data_dir=args.data_dir, device=args.device, n_threads=None)
        summary["public_10x"] = pub_res
        passed = passed and bool(pub_res["passed"])

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Wrote JSON summary to {args.json_out}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
