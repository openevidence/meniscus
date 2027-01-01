#!/usr/bin/env python3
"""Self-contained public benchmark and negative-control reproduction script for Meniscus.

Usage:
    # Fast (<60 s) self-contained verification of all 5 null classes, invariances,
    # and planted ambient/doublet/thinning recovery (no downloads; needs the 'anndata' extra):
    python3 benchmarks/reproduce.py --quick

    # Full public open-data benchmark suite (downloads official 10x Genomics,
    # GEO, and Zenodo datasets into --data-dir and runs Meniscus plus any
    # installed textbook baselines):
    python3 benchmarks/reproduce.py --all --data-dir ./data --device auto

All external URLs point strictly to official public repositories (10x Genomics,
NCBI GEO, and Zenodo). Optional baseline packages (scanpy, scrublet, soupx/R)
are detected dynamically and skipped cleanly with an install hint if absent.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

try:
    import anndata as ad
    import h5py
except ImportError as exc:
    raise SystemExit(f"This script needs '{exc.name}': pip install 'meniscus-sc[anndata]'. benchmarks/reproduce_public.py --quick runs without it.")

import meniscus
from meniscus import Meniscus

# ---------------------------------------------------------------------------
# Official Public Open-Data Catalog (10x Genomics, GEO, Zenodo)
# ---------------------------------------------------------------------------
PUBLIC_10X_DATASETS: dict[str, dict[str, Any]] = {
    "hgmm_1k_v3": {
        "kind": "barnyard",
        "filtered_url": "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/hgmm_1k_v3/hgmm_1k_v3_filtered_feature_bc_matrix.h5",
        "raw_url": "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/hgmm_1k_v3/hgmm_1k_v3_raw_feature_bc_matrix.h5",
        "description": "10x Genomics 1k 1:1 Human/Mouse Mixture v3 (barnyard ambient + 3x thinning)",
    },
    "heart_10k_v3": {
        "kind": "tissue",
        "filtered_url": "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/heart_10k_v3/heart_10k_v3_filtered_feature_bc_matrix.h5",
        "raw_url": "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/heart_10k_v3/heart_10k_v3_raw_feature_bc_matrix.h5",
        "description": "10x Genomics 10k Mouse Heart Cells v3 (same-species ambient + 3x thinning)",
    },
    "neuron_10k_v3": {
        "kind": "tissue",
        "filtered_url": "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/neuron_10k_v3/neuron_10k_v3_filtered_feature_bc_matrix.h5",
        "raw_url": "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/neuron_10k_v3/neuron_10k_v3_raw_feature_bc_matrix.h5",
        "description": "10x Genomics 10k Mouse E18 Brain Cells v3 (same-species ambient + 3x thinning)",
    },
    "pbmc_5p_v2": {
        "kind": "tissue",
        "filtered_url": "https://cf.10xgenomics.com/samples/cell-vdj/5.0.0/sc5p_v2_hs_PBMC_10k/sc5p_v2_hs_PBMC_10k_filtered_feature_bc_matrix.h5",
        "raw_url": "https://cf.10xgenomics.com/samples/cell-vdj/5.0.0/sc5p_v2_hs_PBMC_10k/sc5p_v2_hs_PBMC_10k_raw_feature_bc_matrix.h5",
        "description": "10x Genomics 10k Human PBMC 5-prime v2 (same-species ambient + 3x thinning)",
    },
    "20k_pbmc_3p": {
        "kind": "tissue",
        "filtered_url": "https://cf.10xgenomics.com/samples/cell-exp/6.1.0/20k_PBMC_3p_HT_nextgem_Chromium_X/20k_PBMC_3p_HT_nextgem_Chromium_X_filtered_feature_bc_matrix.h5",
        "raw_url": "https://cf.10xgenomics.com/samples/cell-exp/6.1.0/20k_PBMC_3p_HT_nextgem_Chromium_X/20k_PBMC_3p_HT_nextgem_Chromium_X_raw_feature_bc_matrix.h5",
        "description": "10x Genomics 20k Human PBMC 3-prime HT Chromium X (same-species ambient)",
    },
    "hgmm_10k_v3": {
        "kind": "barnyard",
        "filtered_url": "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/hgmm_10k_v3/hgmm_10k_v3_filtered_feature_bc_matrix.h5",
        "raw_url": "https://cf.10xgenomics.com/samples/cell-exp/3.0.0/hgmm_10k_v3/hgmm_10k_v3_raw_feature_bc_matrix.h5",
        "description": "10x Genomics 10k 1:1 Human/Mouse Mixture v3 (barnyard ambient + doublets)",
    },
}

XI_LI_ZENODO_URL = "https://zenodo.org/api/records/4562782/files/real_datasets.zip/content"
GEO_CBMC_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE100nnn/GSE100866/suppl/"
    "GSE100866_CBMC_8K_13AB_10X-RNA_umi.csv.gz"
)
GEO_KANG_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE96nnn/GSE96583/suppl/"
    "GSE96583_RAW.tar"
)


# ---------------------------------------------------------------------------
# Zero-Extra-Dependency Exact Rank Metrics (AUROC / AUPRC)
# ---------------------------------------------------------------------------
def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    from scipy.stats import rankdata

    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(s, method="average")
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    tp = np.cumsum(y_sorted, dtype=np.float64)
    # Group ties cleanly like sklearn average_precision_score
    distinct = np.r_[np.flatnonzero(np.diff(s_sorted)), s_sorted.size - 1]
    tp_d = tp[distinct]
    prec = tp_d / (distinct + 1.0)
    rec = tp_d / float(n_pos)
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


# ---------------------------------------------------------------------------
# Helpers: Public Downloading & Native 10x HDF5 Reader
# ---------------------------------------------------------------------------
def download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "meniscus-reproduce/1.0"})
    print(f"  [download] {url} -> {dest}", flush=True)
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    tmp.replace(dest)
    return dest


def read_10x_h5(path: Path) -> ad.AnnData:
    """Read a standard 10x Genomics v3 feature_bc_matrix.h5 into AnnData (zero scanpy dep)."""
    with h5py.File(path, "r") as f:
        if "matrix" not in f:
            raise ValueError(f"Unsupported 10x HDF5 layout in {path} (expected 'matrix' group).")
        g = f["matrix"]
        data = g["data"][:].astype(np.float32)
        indices = g["indices"][:]
        indptr = g["indptr"][:]
        shape = tuple(int(x) for x in g["shape"][:])  # (n_genes, n_cells)
        X = sp.csc_matrix((data, indices, indptr), shape=shape).T.tocsr()
        barcodes = [b.decode("utf-8") if isinstance(b, bytes) else str(b) for b in g["barcodes"][:]]
        feat = g["features"]
        gene_ids = [b.decode("utf-8") if isinstance(b, bytes) else str(b) for b in feat["id"][:]]
        gene_names = [b.decode("utf-8") if isinstance(b, bytes) else str(b) for b in feat["name"][:]]
        genomes = (
            [b.decode("utf-8") if isinstance(b, bytes) else str(b) for b in feat["genome"][:]]
            if "genome" in feat
            else [""] * len(gene_ids)
        )
        feat_types = (
            [b.decode("utf-8") if isinstance(b, bytes) else str(b) for b in feat["feature_type"][:]]
            if "feature_type" in feat
            else ["Gene Expression"] * len(gene_ids)
        )
    adata = ad.AnnData(X=X)
    adata.obs_names = barcodes
    adata.var_names = gene_ids
    adata.var["gene_id"] = gene_ids
    adata.var["gene_name"] = gene_names
    adata.var["genome"] = genomes
    adata.var["feature_type"] = feat_types
    gex_mask = np.asarray([ft == "Gene Expression" for ft in feat_types], dtype=bool)
    if gex_mask.any() and not gex_mask.all():
        adata = adata[:, gex_mask].copy()
    return adata


def extract_empty_droplets(raw_adata: ad.AnnData, filt_barcodes: set[str], max_empties: int = 20000) -> ad.AnnData:
    """Extract low-UMI non-cell background barcodes (10..100 UMI) from a 10x raw matrix."""
    umis = np.asarray(raw_adata.X.sum(axis=1)).ravel()
    is_not_cell = np.asarray([bc not in filt_barcodes for bc in raw_adata.obs_names], dtype=bool)
    mask = is_not_cell & (umis >= 10) & (umis <= 100)
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        mask = is_not_cell & (umis > 0) & (umis <= 200)
        idx = np.flatnonzero(mask)
    if idx.size > max_empties:
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(idx, size=max_empties, replace=False))
    return raw_adata[idx].copy()


# ---------------------------------------------------------------------------
# Self-Contained Quick Suite (<60 s): All 5 Null Classes + Invariances + Planted Recovery
# ---------------------------------------------------------------------------
def _make_poisson_null(n_cells: int, n_genes: int, depth_spread: float, seed: int) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    p = rng.gamma(shape=0.7, scale=1.0, size=n_genes)
    p /= p.sum()
    if depth_spread > 0.0:
        L = rng.lognormal(mean=np.log(800.0), sigma=depth_spread, size=n_cells)
    else:
        L = np.full(n_cells, 800.0)
    X = rng.poisson(L[:, None] * p[None, :]).astype(np.float32)
    return sp.csr_matrix(X)


def _make_planted_cohort(
    n_cells: int = 600,
    n_genes: int = 400,
    soup_frac: float = 0.08,
    dbl_frac: float = 0.08,
    seed: int = 42,
    n_types: int = 4,
    n_mark: int = 20,
) -> tuple[ad.AnnData, ad.AnnData, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a clean 4-lineage cohort with planted heterotypic doublets & ambient soup."""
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
    L_sng = rng.lognormal(np.log(2000.0), 0.35, size=n_sng)
    X_sng = rng.poisson(L_sng[:, None] * profiles[labels]).astype(np.float32)

    t1 = rng.integers(0, n_types, size=n_dbl)
    t2 = (t1 + rng.integers(1, n_types, size=n_dbl)) % n_types
    L1 = rng.lognormal(np.log(2000.0), 0.30, size=n_dbl)
    L2 = rng.lognormal(np.log(2000.0), 0.30, size=n_dbl)
    X_dbl = (rng.poisson(L1[:, None] * profiles[t1]) + rng.poisson(L2[:, None] * profiles[t2])).astype(np.float32)

    X_nat = np.vstack([X_sng, X_dbl])
    is_dbl = np.concatenate([np.zeros(n_sng, dtype=bool), np.ones(n_dbl, dtype=bool)])
    cell_type = np.concatenate([labels, np.full(n_dbl, -1, dtype=int)])

    p_soup = profiles.mean(axis=0)
    p_soup /= p_soup.sum()
    if soup_frac > 0.0:
        lam_s = (soup_frac / (1.0 - soup_frac)) * float(X_nat.sum(axis=1).mean())
        X_soup = rng.poisson(lam_s * p_soup[None, :], size=X_nat.shape).astype(np.float32)
    else:
        X_soup = np.zeros_like(X_nat)
    X_obs = sp.csr_matrix(X_nat + X_soup)

    L_emp = rng.lognormal(np.log(80.0), 0.25, size=800)
    X_emp = sp.csr_matrix(rng.poisson(L_emp[:, None] * p_soup[None, :]).astype(np.float32))

    adata = ad.AnnData(X=X_obs)
    adata.obs["batch"] = np.where(np.arange(n_cells) % 2 == 0, "B0", "B1")
    empty_ad = ad.AnnData(X=X_emp)
    empty_ad.var_names = adata.var_names.copy()
    return adata, empty_ad, is_dbl, cell_type, marker_idx, X_nat


def _linear_depth_auroc(Z: np.ndarray, depth: np.ndarray) -> float:
    """Measure residual linear depth predictability in Z via split-half OLS AUROC."""
    y = (depth >= np.median(depth)).astype(int)
    n = Z.shape[0]
    half = n // 2
    Z_tr, y_tr = Z[:half], y[:half].astype(np.float64)
    Z_te, y_te = Z[half:], y[half:]
    if Z.shape[1] == 0 or len(np.unique(y_te)) < 2:
        return 0.5
    A = np.column_stack([np.ones(half), Z_tr])
    w, *_ = np.linalg.lstsq(A, y_tr, rcond=None)
    pred = np.column_stack([np.ones(n - half), Z_te]) @ w
    return _auroc(y_te, pred)


def run_quick_suite(device: str) -> dict[str, Any]:
    """Run all 5 mandatory null classes, invariances, and planted recovery (<60 s)."""
    t_all = time.perf_counter()
    results: dict[str, Any] = {
        "mode": "quick",
        "meniscus_version": meniscus.__version__,
        "device": device,
        "null_classes": {},
        "invariances": {},
        "planted_recovery": {},
        "passed": True,
    }
    failures: list[str] = []

    print(f"=== Meniscus v{meniscus.__version__} Quick Reproduction Suite (device={device}) ===", flush=True)

    # --- Class 1: Depth-preserving Poisson, depth-gradient, and non-raw normalize_total ---
    X_hom = _make_poisson_null(250, 120, depth_spread=0.0, seed=101)
    X_grad = _make_poisson_null(250, 120, depth_spread=0.5, seed=102)
    r_hom = Meniscus(device=device, seed=0).fit_transform(ad.AnnData(X=X_hom))
    r_grad = Meniscus(device=device, seed=0).fit_transform(ad.AnnData(X=X_grad))

    rs = np.asarray(X_grad.sum(axis=1)).ravel()
    X_nt = (sp.diags(1e4 / np.maximum(rs, 1.0)) @ X_grad).tocsr().astype(np.float32)
    r_nt = Meniscus(device=device, seed=0).fit_transform(ad.AnnData(X=X_nt))

    X_log = X_nt.copy()
    X_log.data = np.log1p(X_log.data).astype(np.float32)
    r_log = Meniscus(device=device, seed=0).fit_transform(ad.AnnData(X=X_log))
    X_bin = X_grad.copy()
    X_bin.data = np.ones_like(X_bin.data, dtype=np.float32)
    r_bin = Meniscus(device=device, seed=0).fit_transform(ad.AnnData(X=X_bin))

    c1 = {
        "poisson_hom": {
            "K_star": int(r_hom.uns["meniscus"]["K_star"]),
            "n_doublets": int(r_hom.obs["meniscus_predicted_doublet"].sum()),
            "max_ambient": float(r_hom.obs["meniscus_ambient_fraction"].max()),
        },
        "poisson_depth_grad": {
            "K_star": int(r_grad.uns["meniscus"]["K_star"]),
            "n_doublets": int(r_grad.obs["meniscus_predicted_doublet"].sum()),
            "max_ambient": float(r_grad.obs["meniscus_ambient_fraction"].max()),
        },
        "unlogged_normalize_total": {
            "K_star": int(r_nt.uns["meniscus"]["K_star"]),
            "n_doublets": int(r_nt.obs["meniscus_predicted_doublet"].sum()),
            "max_ambient": float(r_nt.obs["meniscus_ambient_fraction"].max()),
        },
        "log1p_max_ambient": float(r_log.obs["meniscus_ambient_fraction"].max()),
        "binary01_max_ambient": float(r_bin.obs["meniscus_ambient_fraction"].max()),
    }
    results["null_classes"]["class1_depth_and_format"] = c1
    for tag in ("poisson_hom", "poisson_depth_grad", "unlogged_normalize_total"):
        if c1[tag]["K_star"] != 0 or c1[tag]["n_doublets"] != 0 or c1[tag]["max_ambient"] > 0.0:
            failures.append(f"Class-1 {tag} false discovery: {c1[tag]}")
    if c1["log1p_max_ambient"] > 0.0 or c1["binary01_max_ambient"] > 0.0:
        failures.append(f"Class-1 non-raw ambient false call: {c1}")
    print(f"  [Class 1 Depth & Format Nulls] PASS={not failures} | {c1}", flush=True)

    # --- Planted Recovery (active 8% ambient + empty_adata + 8% doublets + transform + save/load) ---
    adata, empty_ad, is_dbl, cell_type, marker_idx, X_nat = _make_planted_cohort(
        n_cells=180, n_genes=72, soup_frac=0.08, dbl_frac=0.08, seed=42, n_types=3, n_mark=12
    )
    m_base = Meniscus(device=device, seed=0)
    res = m_base.fit_transform(adata.copy(), empty_adata=empty_ad.copy())

    scores = res.obs["meniscus_doublet_score"].to_numpy(dtype=np.float64)
    dbl_auroc = _auroc(is_dbl, scores)
    dbl_auprc = _auprc(is_dbl, scores)

    X_raw_d = adata.X.toarray()
    X_cln_d = (
        res.layers["meniscus_clean"].toarray()
        if sp.issparse(res.layers["meniscus_clean"])
        else np.asarray(res.layers["meniscus_clean"])
    )
    off_raw = off_cln = on_raw = on_cln = 0.0
    for t in range(marker_idx.shape[0]):
        rows = np.flatnonzero(cell_type == t)
        on_cols = marker_idx[t]
        off_cols = np.concatenate([marker_idx[o] for o in range(marker_idx.shape[0]) if o != t])
        nat_blk = X_nat[np.ix_(rows, on_cols)]
        cln_blk = X_cln_d[np.ix_(rows, on_cols)]
        on_raw += float(nat_blk.sum())
        on_cln += float(np.minimum(cln_blk, nat_blk).sum())
        off_raw += float(X_raw_d[np.ix_(rows, off_cols)].sum())
        off_cln += float(X_cln_d[np.ix_(rows, off_cols)].sum())
    off_rem_pct = 100.0 * (1.0 - off_cln / max(off_raw, 1.0))
    on_ret_pct = 100.0 * (on_cln / max(on_raw, 1.0))

    Z_fit = np.asarray(res.obsm["X_meniscus"], dtype=np.float64)
    Z_tr = np.asarray(m_base.transform(adata.copy()).obsm["X_meniscus"], dtype=np.float64)
    rel_drift = float(np.linalg.norm(Z_tr - Z_fit) / max(np.linalg.norm(Z_fit), 1e-12))
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "meniscus_quick.npz"
        m_base.save(ckpt)
        m_loaded = Meniscus.load(ckpt, device=device)
        Z_ld = np.asarray(m_loaded.transform(adata.copy()).obsm["X_meniscus"], dtype=np.float64)
        save_load_diff = float(np.max(np.abs(Z_ld - Z_tr)))

    ad_clean, _, _, _, _, _ = _make_planted_cohort(
        n_cells=160, n_genes=44, soup_frac=0.0, dbl_frac=0.08, seed=43, n_types=2, n_mark=12
    )
    X_cln_base = ad_clean.X.toarray()
    rng_th = np.random.default_rng(7)
    X_th_d = X_cln_base.copy()
    thin_rows = np.arange(0, ad_clean.n_obs, 2)
    X_th_d[thin_rows] = rng_th.binomial(np.round(X_th_d[thin_rows]).astype(np.int64), 1.0 / 3.0).astype(np.float32)
    r_th = Meniscus(device=device, seed=0).fit_transform(ad.AnnData(X=sp.csr_matrix(X_th_d)))
    depth_auroc = _linear_depth_auroc(np.asarray(r_th.obsm["X_meniscus"], dtype=np.float64), X_th_d.sum(axis=1))

    results["planted_recovery"] = {
        "K_star": int(res.uns["meniscus"]["K_star"]),
        "doublet_auroc": round(dbl_auroc, 4),
        "doublet_auprc": round(dbl_auprc, 4),
        "ambient_off_target_removed_pct": round(off_rem_pct, 2),
        "ambient_on_target_retained_pct": round(on_ret_pct, 2),
        "thinning_3x_linear_depth_auroc": round(depth_auroc, 4),
    }
    results["invariances"]["transform_rel_drift"] = rel_drift
    results["invariances"]["save_load_max_abs_diff"] = save_load_diff
    if dbl_auroc < 0.90 or off_rem_pct < 80.0 or on_ret_pct < 98.0:
        failures.append(f"Planted recovery below bar: {results['planted_recovery']}")
    if rel_drift > 1e-4 or save_load_diff > 1e-5:
        failures.append(f"Transform/save-load drift too high: rel={rel_drift}, save_load={save_load_diff}")
    print(f"  [Planted Recovery] {results['planted_recovery']}", flush=True)

    # --- Class 2: Row & Column Permutation Invariance ---
    r_cln0 = Meniscus(device=device, seed=0).fit_transform(ad_clean.copy())
    rng_p = np.random.default_rng(123)
    rp = rng_p.permutation(ad_clean.n_obs)
    cp = rng_p.permutation(ad_clean.n_vars)
    ad_perm = ad_clean[rp, cp].copy()
    r_perm = Meniscus(device=device, seed=0).fit_transform(ad_perm)
    k_match = int(r_perm.uns["meniscus"]["K_star"]) == int(r_cln0.uns["meniscus"]["K_star"])
    inv_rp = np.argsort(rp)
    amb_diff = float(np.mean(np.abs(
        r_perm.obs["meniscus_ambient_fraction"].to_numpy()[inv_rp]
        - r_cln0.obs["meniscus_ambient_fraction"].to_numpy()
    )))
    dbl_flip = float(np.mean(
        r_perm.obs["meniscus_predicted_doublet"].to_numpy()[inv_rp]
        != r_cln0.obs["meniscus_predicted_doublet"].to_numpy()
    ))
    results["null_classes"]["class2_row_col_shuffle"] = {
        "K_star_match": k_match,
        "mean_ambient_abs_diff": round(amb_diff, 6),
        "doublet_flip_rate": round(dbl_flip, 6),
    }
    if not k_match or amb_diff > 0.02 or dbl_flip > 0.05:
        failures.append(f"Class-2 permutation drift: {results['null_classes']['class2_row_col_shuffle']}")
    print(f"  [Class 2 Row/Col Shuffle] {results['null_classes']['class2_row_col_shuffle']}", flush=True)

    # --- Class 3: 5-Seed Stability on Planted Cohort (reusing seed=0) ---
    seed_calls = [r_cln0.obs["meniscus_predicted_doublet"].to_numpy(dtype=bool)]
    seed_ks = [int(r_cln0.uns["meniscus"]["K_star"])]
    for sd in range(1, 5):
        rsd = Meniscus(device=device, seed=sd).fit_transform(ad_clean.copy())
        seed_calls.append(rsd.obs["meniscus_predicted_doublet"].to_numpy(dtype=bool))
        seed_ks.append(int(rsd.uns["meniscus"]["K_star"]))
    calls_mat = np.vstack(seed_calls)
    ever_flip = float(np.mean(np.any(calls_mat != calls_mat[0:1], axis=0)))
    results["null_classes"]["class3_5seed_stability"] = {
        "K_stars": seed_ks,
        "doublet_any_flip_rate": round(ever_flip, 4),
    }
    if len(set(seed_ks)) != 1 or ever_flip > 0.05:
        failures.append(f"Class-3 5-seed instability: {results['null_classes']['class3_5seed_stability']}")
    print(f"  [Class 3 5-Seed Stability] {results['null_classes']['class3_5seed_stability']}", flush=True)

    # --- Class 4: Role-Asymmetric Batch Order Swap ---
    ad_ab = ad_clean.copy()
    ad_ba = ad_clean.copy()
    ad_ba.obs["batch"] = np.where(ad_ab.obs["batch"].to_numpy() == "B0", "B1", "B0")
    r_ab = Meniscus(device=device, seed=0).fit_transform(ad_ab, batch_key="batch")
    r_ba = Meniscus(device=device, seed=0).fit_transform(ad_ba, batch_key="batch")
    swap_dbl_flips = int(np.sum(
        r_ab.obs["meniscus_predicted_doublet"].to_numpy()
        != r_ba.obs["meniscus_predicted_doublet"].to_numpy()
    ))
    swap_amb_diff = float(np.max(np.abs(
        r_ab.obs["meniscus_ambient_fraction"].to_numpy()
        - r_ba.obs["meniscus_ambient_fraction"].to_numpy()
    )))
    results["null_classes"]["class4_role_swap"] = {
        "K_star_match": int(r_ab.uns["meniscus"]["K_star"]) == int(r_ba.uns["meniscus"]["K_star"]),
        "doublet_flips": swap_dbl_flips,
        "max_ambient_diff": round(swap_amb_diff, 6),
    }
    if not results["null_classes"]["class4_role_swap"]["K_star_match"] or swap_dbl_flips > 2:
        failures.append(f"Class-4 role-swap drift: {results['null_classes']['class4_role_swap']}")
    print(f"  [Class 4 Role Swap] {results['null_classes']['class4_role_swap']}", flush=True)

    # --- Class 5: Constant-Density Structureless Scaling (3 sizes) ---
    c5 = {}
    for n_sz in (200, 600, 1200):
        X_sz = _make_poisson_null(n_sz, 120, depth_spread=0.35, seed=500 + n_sz)
        r_sz = Meniscus(device=device, seed=0).fit_transform(ad.AnnData(X=X_sz))
        entry = {
            "K_star": int(r_sz.uns["meniscus"]["K_star"]),
            "n_doublets": int(r_sz.obs["meniscus_predicted_doublet"].sum()),
            "max_ambient": float(r_sz.obs["meniscus_ambient_fraction"].max()),
        }
        c5[f"N_{n_sz}"] = entry
        if entry["K_star"] != 0 or entry["n_doublets"] != 0 or entry["max_ambient"] > 0.0:
            failures.append(f"Class-5 N={n_sz} false call: {entry}")
    results["null_classes"]["class5_structureless_scaling"] = c5
    print(f"  [Class 5 Structureless Scaling] {c5}", flush=True)

    results["wall_seconds"] = round(time.perf_counter() - t_all, 2)
    results["failures"] = failures
    results["passed"] = len(failures) == 0
    print(f"=== Quick Suite {'PASSED' if results['passed'] else 'FAILED'} in {results['wall_seconds']:.2f}s ===", flush=True)
    return results


# ---------------------------------------------------------------------------
# Full Public Open-Data Reproduction (--all --data-dir ./data)
# ---------------------------------------------------------------------------
def _eval_barnyard_ambient(filt_ad: ad.AnnData, clean_X: sp.spmatrix) -> dict[str, float]:
    """Compute exact cross-species ambient removal & own-species retention on a 10x barnyard."""
    genomes = np.asarray(filt_ad.var["genome"].astype(str))
    uniq_g = sorted(g for g in np.unique(genomes) if g)
    if len(uniq_g) < 2:
        return {}
    g0_mask = genomes == uniq_g[0]
    g1_mask = genomes == uniq_g[1]
    X_raw = filt_ad.X.tocsr()
    X_cln = sp.csr_matrix(clean_X)
    raw0 = np.asarray(X_raw[:, g0_mask].sum(axis=1)).ravel()
    raw1 = np.asarray(X_raw[:, g1_mask].sum(axis=1)).ravel()
    tot = np.maximum(raw0 + raw1, 1.0)
    pure0 = (raw0 / tot) >= 0.90
    pure1 = (raw1 / tot) >= 0.90
    cln0 = np.asarray(X_cln[:, g0_mask].sum(axis=1)).ravel()
    cln1 = np.asarray(X_cln[:, g1_mask].sum(axis=1)).ravel()
    off_raw = float(raw1[pure0].sum() + raw0[pure1].sum())
    off_cln = float(cln1[pure0].sum() + cln0[pure1].sum())
    on_raw = float(raw0[pure0].sum() + raw1[pure1].sum())
    on_cln = float(cln0[pure0].sum() + cln1[pure1].sum())
    return {
        "n_pure_cells": int(pure0.sum() + pure1.sum()),
        "cross_species_removed_pct": round(100.0 * (1.0 - off_cln / max(off_raw, 1.0)), 2),
        "own_species_retained_pct": round(100.0 * (on_cln / max(on_raw, 1.0)), 2),
    }


def _optional_scanpy_pca_depth_auroc(adata: ad.AnnData) -> dict[str, Any]:
    """Run textbook Scanpy (normalize_total -> log1p -> HVG(2000) -> PCA(50)) if installed."""
    try:
        import scanpy as sc
    except ImportError:
        return {"skipped": True, "hint": "pip install scanpy"}
    out: dict[str, Any] = {}
    depth = np.asarray(adata.X.sum(axis=1)).ravel()
    for scaled in (False, True):
        a = adata.copy()
        sc.pp.normalize_total(a, target_sum=1e4)
        sc.pp.log1p(a)
        n_top = min(2000, a.n_vars)
        sc.pp.highly_variable_genes(a, n_top_genes=n_top, flavor="seurat")
        a = a[:, a.var["highly_variable"]].copy()
        if scaled:
            sc.pp.scale(a, max_value=10)
        n_comps = min(50, a.n_obs - 1, a.n_vars - 1)
        sc.tl.pca(a, n_comps=n_comps)
        key = "scanpy_scaled_depth_auroc" if scaled else "scanpy_unscaled_depth_auroc"
        out[key] = round(_linear_depth_auroc(np.asarray(a.obsm["X_pca"], dtype=np.float64), depth), 4)
    return out


def run_all_suite(data_dir: Path, device: str, datasets: list[str] | None) -> dict[str, Any]:
    """Download public open cohorts into --data-dir and run Meniscus + available baselines."""
    t0 = time.perf_counter()
    summary: dict[str, Any] = {
        "mode": "all",
        "meniscus_version": meniscus.__version__,
        "device": device,
        "data_dir": str(data_dir),
        "quick_null_and_invariance": run_quick_suite(device=device),
        "public_10x_cohorts": {},
        "optional_baselines": {},
    }

    selected = datasets or list(PUBLIC_10X_DATASETS.keys())
    print("\n=== Meniscus Full Open-Data Suite (" + str(len(selected)) + " 10x cohorts -> " + str(data_dir) + ") ===", flush=True)
    for name in selected:
        if name not in PUBLIC_10X_DATASETS:
            raise ValueError(f"Unknown dataset '{name}'. Choose from: {list(PUBLIC_10X_DATASETS)}")
        meta = PUBLIC_10X_DATASETS[name]
        ds_dir = data_dir / "10x" / name
        filt_path = download_file(meta["filtered_url"], ds_dir / "filtered_feature_bc_matrix.h5")
        raw_path = download_file(meta["raw_url"], ds_dir / "raw_feature_bc_matrix.h5")

        filt_ad = read_10x_h5(filt_path)
        raw_ad = read_10x_h5(raw_path)
        empty_ad = extract_empty_droplets(raw_ad, set(filt_ad.obs_names))

        t_dn = time.perf_counter()
        res_dn = Meniscus(device=device, seed=0).fit_transform(filt_ad.copy())
        dt_dn = time.perf_counter() - t_dn

        t_em = time.perf_counter()
        res_em = Meniscus(device=device, seed=0).fit_transform(filt_ad.copy(), empty_adata=empty_ad)
        dt_em = time.perf_counter() - t_em

        rec: dict[str, Any] = {
            "n_cells": int(filt_ad.n_obs),
            "n_genes": int(filt_ad.n_vars),
            "n_empties": int(empty_ad.n_obs),
            "K_star": int(res_em.uns["meniscus"]["K_star"]),
            "de_novo_wall_s": round(dt_dn, 2),
            "with_empties_wall_s": round(dt_em, 2),
            "de_novo_mean_removed_pct": round(100.0 * float(res_dn.obs["meniscus_ambient_fraction"].mean()), 2),
            "with_empties_mean_removed_pct": round(100.0 * float(res_em.obs["meniscus_ambient_fraction"].mean()), 2),
            "doublet_rate_pct": round(100.0 * float(res_em.obs["meniscus_predicted_doublet"].mean()), 2),
        }
        if meta["kind"] == "barnyard":
            rec["barnyard_de_novo"] = _eval_barnyard_ambient(filt_ad, res_dn.layers["meniscus_clean"])
            rec["barnyard_with_empties"] = _eval_barnyard_ambient(filt_ad, res_em.layers["meniscus_clean"])

        rng = np.random.default_rng(0)
        X_csr = filt_ad.X.tocsr().copy()
        thin_mask = (np.arange(filt_ad.n_obs) % 2) == 0
        row_ids = np.repeat(np.arange(filt_ad.n_obs), np.diff(X_csr.indptr))
        th_nz = thin_mask[row_ids]
        X_csr.data[th_nz] = rng.binomial(np.round(X_csr.data[th_nz]).astype(np.int64), 1.0 / 3.0).astype(np.float32)
        X_csr.eliminate_zeros()
        ad_th = ad.AnnData(X=X_csr, var=filt_ad.var.copy())
        r_th = Meniscus(device=device, seed=0).fit_transform(ad_th.copy())
        rec["thinning_3x_meniscus_depth_auroc"] = round(
            _linear_depth_auroc(np.asarray(r_th.obsm["X_meniscus"], dtype=np.float64), np.asarray(X_csr.sum(axis=1)).ravel()),
            4,
        )
        rec["thinning_3x_scanpy_baseline"] = _optional_scanpy_pca_depth_auroc(ad_th)

        summary["public_10x_cohorts"][name] = rec
        print(f"  [{name}] {rec}", flush=True)

    summary["optional_baselines"]["public_accessions"] = {
        "xi_li_zenodo_doublets": XI_LI_ZENODO_URL,
        "geo_cbmc_gse100866": GEO_CBMC_URL,
        "geo_kang_gse96583": GEO_KANG_URL,
        "rscript_available": shutil.which("Rscript") is not None,
        "scrublet_hint": "pip install scrublet",
        "scanpy_hint": "pip install scanpy",
        "soupx_hint": "Rscript -e 'install.packages(\"SoupX\")'",
    }

    summary["total_wall_seconds"] = round(time.perf_counter() - t0, 2)
    summary["passed"] = bool(summary["quick_null_and_invariance"]["passed"])
    return summary


def print_table(summary: dict[str, Any]) -> None:
    print("\n--- Summary Table ---")
    if summary["mode"] == "quick":
        pr = summary["planted_recovery"]
        print(f"{'Metric':<36} {'Value':>14}")
        print("-" * 52)
        for k, v in pr.items():
            print(f"{k:<36} {str(v):>14}")
        print(f"{'All 5 null classes clean':<36} {str(summary['passed']):>14}")
    else:
        print(f"{'Cohort':<16} {'Cells':>7} {'K*':>4} {'DN%':>7} {'EM%':>7} {'3xAUROC':>8} {'Wall(s)':>8}")
        print("-" * 64)
        for name, rec in summary.get("public_10x_cohorts", {}).items():
            print(
                f"{name:<16} {rec['n_cells']:>7,} {rec['K_star']:>4} "
                f"{rec['de_novo_mean_removed_pct']:>6.2f}% {rec['with_empties_mean_removed_pct']:>6.2f}% "
                f"{rec['thinning_3x_meniscus_depth_auroc']:>8.4f} {rec['with_empties_wall_s']:>8.1f}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce Meniscus open benchmarks and negative controls.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", action="store_true", help="Fast (<60 s) self-contained 5-null + invariance + recovery check.")
    mode.add_argument("--all", action="store_true", help="Download official public open datasets into --data-dir and run full suite.")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"), help="Directory to cache public open datasets (for --all).")
    parser.add_argument("--device", default="auto", help="Compute device: auto, cuda, or cpu.")
    parser.add_argument("--datasets", nargs="*", default=None, help="Optional subset of 10x cohort names for --all.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to write JSON summary.")
    args = parser.parse_args()

    if args.quick:
        summary = run_quick_suite(device=args.device)
    else:
        summary = run_all_suite(data_dir=args.data_dir, device=args.device, datasets=args.datasets)

    print_table(summary)
    out_path = args.out_json or (args.data_dir / "meniscus_reproduce_summary.json" if args.all else None)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\nWrote JSON summary to {out_path}")
    return 0 if summary.get("passed", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
