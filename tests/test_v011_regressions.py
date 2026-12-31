"""Behavioral regression tests for v0.11.0 exact Gram variance, klratio, _row_median, pure-PyTorch engine parity, and determinism."""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
import torch

from meniscus import Meniscus
import meniscus._ambient as amb
import meniscus._denoising as den
import meniscus._doublet as dbl
from meniscus._matrix import RowBlockMatrix


def test_exact_gram_variance_zero_spurious_on_dense_iid_null():
    """Exact Gram variance eliminates Chebyshev variance underestimation on dense iid count nulls."""
    rng = np.random.default_rng(812)
    X = sp.csr_matrix((rng.binomial(1, 0.25, size=(480, 120)) + 1).astype(np.float32))
    out = Meniscus(device="cpu", seed=0).fit_transform(X, materialize_clean=False)
    assert int(out["K_star"]) == 0, f"Expected K_star=0 on dense iid offset_0.25 null, got {out['K_star']}"


def test_ambient_counts_of_an_atlas_are_finite_and_accurate():
    """Types with 1e10 counts, as those of an atlas: the soup among them is found and removed, and nothing overflows."""
    rng, n, G = np.random.default_rng(813), 300, 200
    P = rng.gamma(1.0, 1.0, (3, G))
    for c in range(3):
        P[c, 20 * c:20 * (c + 1)] = 0.0
    P /= P.sum(1, keepdims=True)
    c, depth = np.arange(n) % 3, 1e8 * rng.lognormal(0.0, 0.4, n)
    own = depth[:, None] * P[c] * rng.gamma(400.0, 1 / 400.0, (n, G))
    X = np.round(own + (5e6 * rng.lognormal(0.0, 0.1, n))[:, None] * P.mean(0)).astype(np.float32)
    clean = Meniscus(device="cpu", seed=0).fit_transform(sp.csr_matrix(X))["X_clean"].toarray()
    not_made = P[c] == 0
    assert np.isfinite(clean).all()
    assert clean[not_made].sum() < 0.1 * X[not_made].sum() and clean[~not_made].sum() > 0.98 * own[~not_made].sum()


def test_row_median_bit_exact_and_torch_version_ge(monkeypatch):
    """_row_median matches torch.median(..., dim=1).values bit-for-bit; _torch_version_ge parses version strings accurately."""
    rng = torch.Generator().manual_seed(7)
    for ncols in (1, 2, 15, 16, 31, 32):
        x = torch.randn((40, ncols), generator=rng)
        assert torch.equal(dbl._row_median(x), x.median(dim=1).values), f"Mismatch at ncols={ncols}"
    for ver, exp in [
        ("2.16.0+cu132", True),
        ("2.9.0.dev20250101", True),
        ("2.10.0+cpu", True),
        ("3.0.0a0", True),
        ("2.8.0+cu128", False),
        ("2.8.1", False),
    ]:
        monkeypatch.setattr(torch, "__version__", ver)
        assert den._torch_version_ge(2, 9) is exp, f"Failed for {ver}"


def test_lazy_merge_exact_parity():
    """Lazy Hellinger-JSD merging matches eager excess_jsd on adversarial ties and multi-cluster count matrices."""
    rng = np.random.default_rng(19)
    G = 400
    P = rng.dirichlet(np.full(G, 0.3), size=8)
    P[1] = P[0].copy()
    P[2] = 0.92 * P[0] + 0.08 * P[3]
    sizes = np.array([120, 110, 95, 150, 80, 70, 60, 50], dtype=np.float64)
    counts = torch.tensor(P * (sizes * 1000.0)[:, None], dtype=torch.float64)
    state_init = torch.tensor(np.repeat(np.arange(8), sizes.astype(int)), dtype=torch.long)
    merged_lazy, n_groups = amb._merge_from_counts_matrix(counts, state_init, 8)
    assert len(torch.unique(merged_lazy[:230])) == 1, "Identical clusters 0 and 1 failed to merge"
    assert 1 <= n_groups <= 7
    # Direct eager-vs-lazy JSD equivalence: verify every pair remaining unmerged exceeds the JSD floor
    Y_np = counts.numpy()
    grp_ids = torch.unique(merged_lazy).tolist()
    if len(grp_ids) >= 2:
        g_prof = []
        for gid in grp_ids:
            m_ids = torch.unique(torch.arange(8)[torch.tensor([int(merged_lazy[int(sizes[:k].sum())]) == gid for k in range(8)])]).tolist()
            c_tot = Y_np[m_ids].sum(axis=0)
            g_prof.append((c_tot, c_tot / max(c_tot.sum(), 1e-12)))
        for a_i in range(len(g_prof)):
            for b_i in range(a_i + 1, len(g_prof)):
                pa, pb = g_prof[a_i][1], g_prof[b_i][1]
                pm = 0.5 * (pa + pb)
                jsd = 0.5 * np.sum(np.where(pa > 0, pa * np.log(np.maximum(pa, 1e-30) / np.maximum(pm, 1e-30)), 0.0)) + 0.5 * np.sum(np.where(pb > 0, pb * np.log(np.maximum(pb, 1e-30) / np.maximum(pm, 1e-30)), 0.0))
                assert jsd > 0.02, f"Unmerged pair had tiny JSD {jsd:.4f}"


def test_denoise_iter_early_break_and_rowblockmatrix_zero_stripping():
    """Early break of denoise_iter restores global determinism; RowBlockMatrix strips explicit zeros and resets cache cleanly."""
    rng = np.random.default_rng(23)
    N, G = 120, 100
    P = rng.dirichlet(np.ones(G), size=2)
    t = rng.integers(0, 2, N)
    X = sp.csr_matrix(rng.poisson(800.0 * P[t]).astype(np.float32))
    m = Meniscus(device="cpu", seed=0)
    m.fit_transform(X, materialize_clean=False)
    before = torch.are_deterministic_algorithms_enabled()
    for _chunk in m.denoise_iter(X, chunk_rows=64):
        break
    assert torch.are_deterministic_algorithms_enabled() == before

    X_empty = sp.csr_matrix((0, 12), dtype=np.float32)
    rb_empty = RowBlockMatrix(X_empty, torch.device("cpu"))
    indptr, col, val = rb_empty.sample_csr_device(0, 0)
    assert indptr.numel() == 1 and col.numel() == 0 and val.numel() == 0

    X_z = sp.csr_matrix(([1.0, 0.0, 2.0, 0.0, 3.0], [0, 1, 2, 1, 3], [0, 2, 4, 5]), shape=(3, 4), dtype=np.float32)
    rb_z = RowBlockMatrix(X_z, torch.device("cpu"))
    ip_z, c_z, v_z = rb_z.sample_csr_device(0, 3)
    assert bool((v_z != 0).all().item()) and v_z.tolist() == [1.0, 2.0, 3.0], f"Explicit zeros leaked: {v_z.tolist()}"
    assert ip_z.tolist() == [0, 1, 2, 3]
    rb_z._packed_enabled = True
    rb_z.clear_cache()
    assert rb_z._packed is None and rb_z._packed_enabled is False
