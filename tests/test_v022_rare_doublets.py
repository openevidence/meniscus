"""Behavioral regressions for Meniscus v0.22.0:
1. Rare-cell-type doublet purity & unbiased log-Bayes factor (unit-sphere clustering + exact Radon-Nikodym importance weighting):
   pure 1.3% rare cell types with ||Z_rare|| >> ||Z_host|| must keep strongly negative log-Bayes factor (no unweighted alpha_cross
   density inflation) and <=10% false calls while true heterotypic doublets retain >=80% recall.
2. HDF5 AnnData.write_h5ad() round-trip safety on fit_transform() outputs (empty_adata, round_counts, n_threads, 10x MEX).
"""
from __future__ import annotations

import gzip
import numpy as np
import scipy.io
import scipy.sparse as sp
import anndata as ad
import pandas as pd
import torch

from meniscus import Meniscus
from meniscus._matrix import RowBlockMatrix
from meniscus._spectral import anscombe_nb_svd
from meniscus._doublet import score_doublets_nb_pu
from meniscus._parallel import thread_budget


def test_v022_rare_cell_type_unbiased_log_bf_and_high_true_doublet_recall():
    """A 1.3% pure distinct rare cell type must have strongly negative median log_bf (<= -0.5) and <=10% FP while true doublets hit >=80%."""
    rng = np.random.default_rng(2022)
    G = 700
    P = np.full((8, G), 0.25, dtype=np.float64)
    P[:, 120:] = 0.0
    P[0, :60] = 3.0
    P[1, 60:120] = 2.8
    P[2, 120:170] = 1.8
    for r in range(5):
        P[3 + r, 170 + r * 100 : 170 + (r + 1) * 100] = 25.0
    P /= P.sum(axis=1, keepdims=True)

    rows = [
        rng.poisson(rng.lognormal(np.log(1500.0), 0.45, size=1100)[:, None] * P[0]),
        rng.poisson(rng.lognormal(np.log(1500.0), 0.45, size=180)[:, None] * P[1]),
        rng.poisson(rng.lognormal(np.log(3200.0), 0.40, size=18)[:, None] * (0.82 * P[2] + 0.18 * P[0])),
    ]
    for r in range(5):
        rows.append(rng.poisson(rng.lognormal(np.log(2500.0), 0.40, size=4)[:, None] * P[3 + r]))
    d1 = rng.lognormal(np.log(1500.0), 0.35, size=90)
    d2 = rng.lognormal(np.log(1500.0), 0.35, size=90)
    rows.append(rng.poisson(d1[:70, None] * P[0] + d2[:70, None] * P[1]))
    rows.append(rng.poisson(d1[70:, None] * P[0] + d2[70:, None] * P[2]))
    X0 = sp.csr_matrix(np.vstack(rows).astype(np.float32))
    X = X0[:, np.asarray(X0.sum(0)).ravel() > 0].tocsr()

    N, G_a = X.shape
    mat = RowBlockMatrix(X, device=torch.device("cpu"))
    ss = np.array([0, N], dtype=np.int64)
    phi_s = torch.ones(1, dtype=torch.float32)
    with thread_budget(None):
        spec = anscombe_nb_svd(mat, torch.ones(N, dtype=torch.float32), None, 1, None, seed=0)
        res = score_doublets_nb_pu(mat, phi_s, spec, ss, 1, G_a, seed=0)

    zn = np.linalg.norm(spec["Z"].numpy(), axis=1)
    rare_sl = slice(1280, 1298)
    dbl_sl = slice(1318, N)
    assert float(np.median(zn[rare_sl])) >= 6.0 * float(np.median(zn[:1280]))

    pr = res["doublet_prob"].numpy()
    bf = res["log_bf"].numpy()
    assert float((pr[rare_sl] >= 0.5).mean()) <= 0.10, f"Pure rare FP too high: {(pr[rare_sl] >= 0.5).sum()}/18"
    assert float(np.median(bf[rare_sl])) <= -0.50, (
        f"Unweighted proposal bias inflated pure rare log_bf: median={float(np.median(bf[rare_sl])):.3f}"
    )
    assert float((pr[dbl_sl] >= 0.5).mean()) >= 0.80, f"True doublet recall too low: {(pr[dbl_sl] >= 0.5).sum()}/90"


def test_v022_single_dominant_host_pure_rare_log_bf_not_positive():
    """On a 94% single-host tissue with a 1.3% pure rare cluster, pure rare singlets must never have positive median log_bf."""
    rng = np.random.default_rng(2022)
    G = 700
    P = np.full((7, G), 0.25, dtype=np.float64)
    P[:, 120:] = 0.0
    P[0, :120] = 2.0
    P[1, 120:170] = 1.8
    for r in range(5):
        P[2 + r, 170 + r * 100 : 170 + (r + 1) * 100] = 15.0
    P /= P.sum(axis=1, keepdims=True)

    rows = [
        rng.poisson(rng.lognormal(np.log(1500.0), 0.45, size=1350)[:, None] * P[0]),
        rng.poisson(rng.lognormal(np.log(3200.0), 0.40, size=20)[:, None] * (0.82 * P[1] + 0.18 * P[0])),
    ]
    for r in range(5):
        rows.append(rng.poisson(rng.lognormal(np.log(2500.0), 0.40, size=4)[:, None] * P[2 + r]))
    d1 = rng.lognormal(np.log(1500.0), 0.35, size=45)
    d2 = rng.lognormal(np.log(3200.0), 0.35, size=45)
    rows.append(rng.poisson(d1[:, None] * P[0] + d2[:, None] * P[1]))
    X0 = sp.csr_matrix(np.vstack(rows).astype(np.float32))
    X = X0[:, np.asarray(X0.sum(0)).ravel() > 0].tocsr()

    N, G_a = X.shape
    mat = RowBlockMatrix(X, device=torch.device("cpu"))
    ss = np.array([0, N], dtype=np.int64)
    phi_s = torch.ones(1, dtype=torch.float32)
    with thread_budget(None):
        spec = anscombe_nb_svd(mat, torch.ones(N, dtype=torch.float32), None, 1, None, seed=0)
        res = score_doublets_nb_pu(mat, phi_s, spec, ss, 1, G_a, seed=0)

    med_bf = float(np.median(res["log_bf"].numpy()[1350:1370]))
    assert med_bf <= -1.0, f"Pure rare singlets inflated to median log_bf={med_bf:.3f} (expected <= -1.0)"


def test_v022_h5ad_write_roundtrip_with_empty_round_counts_threads_and_mex(tmp_path):
    """fit_transform() outputs with empty_adata, round_counts=True, n_threads=2, and 10x MEX must serialize cleanly via write_h5ad."""
    rng = np.random.default_rng(462)
    G = 120
    P = np.full((2, G), 0.15)
    P[0, :40] = 6.0
    P[1, 40:80] = 6.0
    P /= P.sum(axis=1, keepdims=True)
    p_soup = 0.5 * P[0] + 0.5 * P[1]

    X_cells = sp.csr_matrix(np.vstack([
        rng.poisson(1200.0 * P[0] + 180.0 * p_soup, size=(90, G)),
        rng.poisson(1200.0 * P[1] + 180.0 * p_soup, size=(90, G)),
    ]).astype(np.float32))
    X_emp = sp.csr_matrix(rng.poisson(60.0 * p_soup, size=(120, G)).astype(np.float32))
    var = pd.DataFrame({"gene_id": [f"G{i}" for i in range(G)]}, index=[f"sym_{i}" for i in range(G)])
    ad_cells = ad.AnnData(X_cells, obs=pd.DataFrame({"sample": ["s0"] * 90 + ["s1"] * 90}, index=[f"c{i}" for i in range(180)]), var=var.copy())
    ad_emp = ad.AnnData(X_emp, obs=pd.DataFrame({"sample": ["s0"] * 60 + ["s1"] * 60}, index=[f"e{i}" for i in range(120)]), var=var.copy())

    try:
        m = Meniscus(device="cpu", seed=0, n_threads=2)
        res = m.fit_transform(ad_cells, sample_key="sample", empty_adata=ad_emp, round_counts=True, copy=True)
    except TypeError as exc:
        raise AssertionError(f"v0.22.0 workflow arguments (n_threads / round_counts) unavailable: {exc}") from None

    out_p = tmp_path / "roundtrip.h5ad"
    res.write_h5ad(out_p)
    rt = ad.read_h5ad(out_p)
    assert "meniscus" in rt.uns and "K_star" in rt.uns["meniscus"]
    assert rt.layers["meniscus_clean"].dtype == np.int32

    mex = tmp_path / "mex_dir"
    mex.mkdir()
    with gzip.open(mex / "matrix.mtx.gz", "wb") as fh:
        scipy.io.mmwrite(fh, X_cells.T.tocoo().astype(np.int32))
    with gzip.open(mex / "barcodes.tsv.gz", "wt") as fh:
        fh.write("\n".join(f"bc{i}-1" for i in range(180)) + "\n")
    with gzip.open(mex / "features.tsv.gz", "wt") as fh:
        fh.write("\n".join(f"G{i}\tsym_{i}\tGene Expression" for i in range(G)) + "\n")
    try:
        res_mex = Meniscus(device="cpu", seed=0).fit_transform(mex, materialize_clean=False)
    except Exception as exc:
        raise AssertionError(f"10x MEX directory ingestion failed: {exc}") from None
    out_mex = tmp_path / "mex_rt.h5ad"
    res_mex.write_h5ad(out_mex)
    assert ad.read_h5ad(out_mex).n_obs == 180
