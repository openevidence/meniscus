"""Behavioral regressions for v0.23.0: no cap on cells, genes, cell types or micro-states hides biology.

1. Doublets: markers of a cell type that is rarer than one droplet in a hundred count as mutually exclusive; every droplet of
   a large channel is in the reference; a tissue of forty lineages keeps all of them, and its doublets are found.
2. Ambient RNA: more than twelve cell types stay apart, so that a program that one kind of every family lacks shows its soup,
   and a type whose droplets capture less of it does not deny it to all others.
3. ``denoise(return_sparse_operator=True)`` is the reversible, ambient-weighted operator at any number of cells.
4. The embedding has as many components as there are (more than 128), its null is drawn for every cell, and batches are aligned
   on as many anchors as the cells resolve.
5. Counts of a large .h5ad file are packed without loss, and the result has everything that the file has.
6. Log-normalized and presence (0/1) values of one cell type of any depth have no structure and no doublets.
"""
from __future__ import annotations

from pathlib import Path

import inspect
import math

import numpy as np
import pytest
import scipy.sparse as sp
import torch

import meniscus._alignment as alignment
import meniscus._ambient as amb
import meniscus._denoising as denoising
import meniscus._doublet as dbl
import meniscus._matrix as matrix
import meniscus._spectral as spectral
import meniscus.model as model
from meniscus import Meniscus
from meniscus._denoising import _build_loo_transition_operator, _build_reversible_factors, denoise_adaptive_manifold_eb
from meniscus._matrix import RowBlockMatrix
from meniscus._spectral import anscombe_nb_svd


def _profiles(types: int, genes: int, markers: int, shared: float, rng: np.random.Generator) -> np.ndarray:
    P = np.tile(shared * rng.lognormal(0.0, 0.5, genes), (types, 1))
    P[:, : types * markers] = 0.0
    for k in range(types):
        P[k, k * markers : (k + 1) * markers] = rng.uniform(0.5, 2.0, markers)
    return P / P.sum(1, keepdims=True)


def _droplets(P: np.ndarray, singlets: np.ndarray, pairs: np.ndarray, depth: float, rng: np.random.Generator) -> sp.csr_matrix:
    size = lambda n: rng.lognormal(np.log(depth), 0.35, (n, 1))
    rows = [rng.poisson(size(len(t)) * P[t]) for t in np.array_split(singlets, max(1, len(singlets) // 5000))]
    X = np.vstack([*rows, rng.poisson(size(len(pairs)) * P[pairs[:, 0]] + size(len(pairs)) * P[pairs[:, 1]])])
    return sp.csr_matrix(X[:, X.sum(0) > 0].astype(np.float32))


def _scored(X: sp.csr_matrix) -> np.ndarray:
    mat = RowBlockMatrix(X, device=torch.device("cpu"))
    spec = anscombe_nb_svd(mat, torch.ones(X.shape[0]), None, 1, None, seed=0)
    return dbl.score_doublets_nb_pu(mat, torch.ones(1), spec, np.array([0, X.shape[0]]), 1, X.shape[1], seed=0)["doublet_prob"].numpy()


def test_markers_of_a_rare_cell_type_are_mutually_exclusive(monkeypatch):
    """Droplets that hold a cell of a 0.4% type and a common one show markers that no single cell shows together."""
    rng = np.random.default_rng(1)
    P = _profiles(5, 800, 120, 0.3, rng)
    common = rng.integers(0, 4, 4960)
    singlets, pairs = np.r_[common, np.full(20, 4)], np.c_[np.full(16, 4), np.arange(16) % 4]
    X = _droplets(P, singlets, np.r_[pairs, rng.integers(0, 4, (200, 2))], 1500.0, rng)
    rare, both = slice(4960, 4980), slice(4980, 4996)
    assert np.asarray((X[:, 480:600] > 0).mean(0)).max() < 0.01

    told, score = [], dbl._eval_coexpr_exclusivity_stream
    monkeypatch.setattr(dbl, "_eval_coexpr_exclusivity_stream", lambda *a, **k: told.append(score(*a, **k)) or told[-1])
    monkeypatch.setattr(dbl, "_PASS2_MC_REPS", 2)
    called = _scored(X) >= 0.5
    exclusive = told[-1].numpy()
    single = np.r_[exclusive[:4960], exclusive[rare]]
    assert np.median(exclusive[both]) > np.quantile(single, 0.99), (
        f"a rare and a common cell together score {np.median(exclusive[both]):.2f}, single cells up to {np.quantile(single, 0.99):.2f}")
    assert called[both].mean() >= 0.8 and called[rare].mean() <= 0.1 and called[:4960].mean() <= 0.01


def test_every_droplet_of_a_large_channel_is_in_the_reference(monkeypatch):
    """Of 45,000 droplets none is left out: a type of 68 cells is found among its neighbours whole."""
    rng = np.random.default_rng(2)
    P = _profiles(5, 60, 10, 0.3, rng)
    X = _droplets(P, np.r_[rng.integers(0, 4, 44_732), np.full(68, 4)], rng.integers(0, 4, (200, 2)), 120.0, rng)

    class Seen(Exception):
        pass

    def look(observed, reference, synthetic, *args, **kwargs):
        raise Seen(observed, reference, len(synthetic))

    monkeypatch.setattr(dbl, "_ratio_pair", look)
    with pytest.raises(Seen) as seen:
        _scored(X)
    observed, reference, _ = seen.value.args
    held = {row.tobytes() for row in reference.numpy()}
    missing = sum(row.tobytes() not in held for row in observed[44_732:44_800].numpy())
    assert missing == 0 and len(reference) == 45_000, f"{missing} of 68 rare cells, and {45_000 - len(reference)} of all, are not in the reference"

    # A bank of bounded size takes from the states that have most: a rare one keeps what the full set would give it, and the weights are exact.
    natural = 90_000 * np.array([0.6, 0.3, 0.0985, 0.0015])
    first, thinned, bank = dbl._nested_budgets(natural, [4000, 12_000, 40_000])
    np.testing.assert_allclose([first.sum(), thinned.sum(), bank.sum()], [4000, 12_000, 40_000])
    np.testing.assert_allclose(first / first.sum(), natural / natural.sum())
    assert thinned[3] == bank[3] == natural[3] and (first <= thinned).all() and (thinned <= bank).all() and (bank <= natural).all()
    state = torch.arange(4)
    share = torch.as_tensor(natural / natural.sum())
    parents, (_, _, weight) = dbl._first_parents(share.float(), state, share, 90_000, [4000, 12_000, 40_000], torch.Generator().manual_seed(0))
    np.testing.assert_allclose(torch.bincount(parents, weight[parents].double(), 4).numpy() / 40_000, share.numpy(), rtol=0.05)


def test_forty_lineages_stay_apart_and_their_doublets_are_found(monkeypatch):
    rng = np.random.default_rng(3)
    P = _profiles(40, 600, 12, 0.05, rng)
    pairs = rng.integers(0, 40, (200, 2))
    X = _droplets(P, np.arange(7200) % 40, pairs, 1500.0, rng)
    kept, fit = [], dbl._fit_core_lineages

    def lineages(*args, **kwargs):
        out = fit(*args, **kwargs)
        kept.append(len(out[0][0] if isinstance(out[0], tuple) else out[0]))
        return out

    monkeypatch.setattr(dbl, "_fit_core_lineages", lineages)
    monkeypatch.setattr(dbl, "_PASS2_MC_REPS", 1)
    called = _scored(X) >= 0.5
    assert kept[-1] >= 38, f"{kept[-1]} of 40 lineages are left"
    assert called[7200:][pairs[:, 0] != pairs[:, 1]].mean() >= 0.9 and called[:7200].mean() <= 0.01


def _families(soup: float, cells: int, rng: np.random.Generator, families: int = 12, markers: int = 20, program: int = 25) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Counts of native RNA and of soup, and which genes every droplet's cell makes: families of two kinds each, which differ by a program that is the same in all of them. Most of the soup is from cells of the first kind."""
    types, genes = 2 * families, families * markers + 2 * program + 30
    P = np.tile(0.05 * rng.lognormal(0.0, 0.5, genes), (types, 1))
    P[:, :-30] = 0.0
    for f in range(families):
        P[2 * f : 2 * f + 2, f * markers : (f + 1) * markers] = rng.uniform(1.5, 3.0, markers)
    for kind in range(2):
        first = families * markers + kind * program
        P[kind::2, first : first + program] = np.linspace(0.5, 1.5, program)
    P /= P.sum(1, keepdims=True)
    t = np.arange(cells) % types
    lost = np.where(np.arange(types) % 2, 0.13, 1.0) @ P
    native = rng.poisson(rng.lognormal(np.log(800.0), 0.35, (cells, 1)) * P[t])
    return native, rng.poisson(800.0 * soup * lost / lost.sum(), native.shape), P[t] > 0


def test_more_than_twelve_cell_types_judge_the_soup(monkeypatch):
    """Joined to twelve, both kinds of every family are one type, none is left that lacks either program, and a quarter of its soup stays."""
    judged, fit = [], amb._fit_sample
    monkeypatch.setattr(amb, "_fit_sample", lambda *a, **k: judged.append(fit(*a, **k)) or judged[-1])
    native, soup, made = _families(0.08, 2400, np.random.default_rng(5))
    X = native + soup
    out = Meniscus(device="cpu", seed=0).fit_transform(sp.csr_matrix(X.astype(np.float32)))
    clean = out["X_clean"].toarray()
    program = np.zeros_like(made)
    program[:, 240:290] = True
    removed = 1 - clean[program & ~made].sum() / X[program & ~made].sum()
    kept = np.minimum(clean, native).sum() / native.sum()
    assert out["M_lin"] >= 18 and len(judged[0]["foreign"]) >= 18, f"{len(judged[0]['foreign'])} of {out['M_lin']} types judge the soup"
    assert removed >= 0.95, f"{removed:.1%} of the soup's program RNA is removed where it is not made"
    assert kept >= 0.985, f"{kept:.2%} of native RNA is kept"


def test_twenty_four_clean_cell_types_lose_nothing():
    native, _, _ = _families(0.0, 1200, np.random.default_rng(6))
    out = Meniscus(device="cpu", seed=0).fit_transform(sp.csr_matrix(native.astype(np.float32)))
    assert native.sum() - out["X_clean"].sum() == 0.0


def test_tiles_of_genes_change_nothing(monkeypatch):
    """Tables are made tile by tile."""
    native, soup, _ = _families(0.1, 400, np.random.default_rng(7), families=3)
    X = sp.csr_matrix((native + soup).astype(np.float32))
    run = lambda: Meniscus(device="cpu", seed=0).fit_transform(X)["X_clean"].toarray()
    whole = run()
    monkeypatch.setattr(amb, "GENES", 300)
    monkeypatch.setattr(amb, "FEW_GENES", (37, 37))
    assert np.abs(run() - whole).max() < 1e-2


@pytest.mark.parametrize("types", [10, 20])
def test_a_rare_type_whose_droplets_capture_little_does_not_veto_the_soup(types):
    """In 27% soup 25 droplets of one type hold less soup than the others, and fewer molecules than those hold soup."""
    rng = np.random.default_rng(5)
    P = _profiles(types, 300, 200 // types, 0.01, rng)
    t = np.r_[rng.integers(0, types - 1, 1175), np.full(25, types - 1)]
    depth, capture = np.r_[rng.lognormal(np.log(1500.0), 0.35, 1175), np.full(25, 100.0)], np.where(t < types - 1, 1.0, 0.4)
    native = rng.poisson(depth[:, None] * P[t])
    X = native + rng.poisson(600.0 * capture[:, None] * P[:-1].mean(0))
    clean = Meniscus(device="cpu", seed=0).fit_transform(sp.csr_matrix(X.astype(np.float32)))["X_clean"].toarray()
    off = P[t] == 0
    removed, kept = 1 - clean[off].sum() / X[off].sum(), np.minimum(clean, native).sum() / native.sum()
    assert removed >= 0.95, f"{removed:.1%} of the soup is removed where its genes are not made"
    assert kept >= 0.97, f"{kept:.2%} of native RNA is kept"


def test_the_operator_of_a_large_atlas_is_reversible_and_weighted():
    """Above 100,000 cells the operator is applied from its factors: the same leave-self-out operator that denoise() uses."""
    rng = np.random.default_rng(8)
    n = 100_500
    Z = (rng.normal(size=(n, 3)) + 6.0 * np.eye(3)[rng.integers(0, 3, n)]).astype(np.float32)
    X = sp.csr_matrix(rng.poisson(rng.lognormal(3.0, 0.6, (n, 1)) * np.full((1, 4), 0.25)).astype(np.float32))
    rho = rng.uniform(0.0, 0.8, n)
    device, batch, theta = torch.device("cpu"), np.zeros(n, dtype=np.int64), np.full(4, 10.0, dtype=np.float32)
    K, L = denoise_adaptive_manifold_eb(X, Z, theta, batch, device, return_sparse_operator=True, ambient_fraction=rho)
    B, C, d = _build_reversible_factors(_build_loo_transition_operator(Z, device)[0], np.maximum(L.astype(np.float64), 1.0), ambient_fraction=rho)
    x = rng.normal(size=(n, 2))
    want = B @ (C @ x) - d[:, None] * x
    assert K.shape == (n, n)
    assert np.abs(K @ x - want).max() < 1e-9, f"the operator is off by up to {np.abs(K @ x - want).max():.3f}"
    np.testing.assert_allclose(K @ x[:, 0], want[:, 0], atol=1e-9)
    np.testing.assert_allclose(K.T @ x, C.T @ (B.T @ x) - d[:, None] * x, atol=1e-9)
    assert K.B.nnz + K.C.nnz <= 2 * 50 * n


def test_the_factored_operator_equals_the_sparse_one():
    rng = np.random.default_rng(9)
    Z = rng.normal(size=(300, 4)).astype(np.float32)
    X = sp.csr_matrix(rng.poisson(3.0, (300, 20)).astype(np.float32))
    K, L = denoise_adaptive_manifold_eb(X, Z, np.full(20, 10.0), np.zeros(300, dtype=np.int64), torch.device("cpu"), return_sparse_operator=True)
    operator = getattr(denoising, "ReversibleOperator", None)
    assert operator is not None, "there is no factored operator"
    factors = _build_reversible_factors(_build_loo_transition_operator(Z, torch.device("cpu"))[0], np.maximum(L.astype(np.float64), 1.0))
    np.testing.assert_allclose(operator(*factors) @ np.eye(300), K.toarray(), atol=1e-6)


def _organism(types: int, cells: int, genes: int, markers: int, depth: float, rest: float, seed: int) -> sp.csr_matrix:
    P = np.full((types, genes), rest)
    for k in range(types):
        P[k, k * markers : (k + 1) * markers] = 1.0
    P /= P.sum(1, keepdims=True)
    return sp.csr_matrix(np.random.default_rng(seed).poisson(depth * P[np.arange(cells) % types]).astype(np.float32))


def test_more_than_128_components():
    """150 cell types span 149 dimensions."""
    X = _organism(150, 4500, 1500, 10, 1500.0, 0.0005, 11)
    mat = RowBlockMatrix(X, device=torch.device("cpu"))
    found = anscombe_nb_svd(mat, torch.ones(X.shape[0]), None, 1, None, seed=0)["K_star"]
    assert found == 149, f"{found} components of 149"


def test_the_null_is_drawn_for_every_cell(monkeypatch):
    """20,000 cells alike: the null has as many, and nothing is found."""
    rng = np.random.default_rng(12)
    p = rng.dirichlet(np.full(300, 0.5))
    X = sp.csr_matrix(rng.poisson(rng.lognormal(np.log(60.0), 0.5, (20_000, 1)) * p).astype(np.float32))
    drawn, poisson = set(), torch.poisson
    held = getattr(spectral, "_draw_nb", None)
    if held is None:                                                           # v0.22.0: how many cells its dense draws have
        monkeypatch.setattr(torch, "poisson", lambda mean, *a, **k: drawn.add(mean.shape[0]) or poisson(mean, *a, **k))
    else:
        cells = []
        monkeypatch.setattr(spectral, "_draw_nb", lambda depth, *a: cells.append(len(depth)) or held(depth, *a))
    mat = RowBlockMatrix(X, device=torch.device("cpu"))
    found = anscombe_nb_svd(mat, torch.ones(X.shape[0]), None, 1, None, seed=0)["K_star"]
    drawn = drawn if held is None else {sum(cells) // 3}
    assert drawn == {20_000}, f"the null has {drawn} cells of 20,000"
    assert found == 0


def test_the_sparse_draw_follows_the_negative_binomial_law():
    draw = getattr(spectral, "_draw_nb", None)
    assert draw is not None, "there is no draw that skips zeros"
    depth, p, theta = torch.full((40_000,), 30.0), torch.tensor([0.5, 0.1, 0.02, 0.38]), torch.tensor([1.0, 1.0, 3.0, 200.0])
    row, gene, x = draw(depth, p, theta, (0, 1, 2))
    again = draw(depth, p, theta, (0, 1, 2))
    assert all(torch.equal(a, b) for a, b in zip((row, gene, x), again))
    X = np.zeros((40_000, 4))
    X[row.numpy(), gene.numpy()] = x.numpy()
    mean = 30.0 * p.numpy()
    np.testing.assert_allclose(X.mean(0), mean, rtol=0.03)
    np.testing.assert_allclose(X.var(0), mean + mean**2 / theta.numpy(), rtol=0.06)
    np.testing.assert_allclose((X == 0).mean(0), (1 + mean / theta.numpy()) ** -theta.numpy(), atol=0.01)
    assert (np.diff(row.numpy() * 4 + gene.numpy()) > 0).all() and (x >= 1).all()


def test_anchors_grow_with_the_cells_and_tiles_change_nothing(monkeypatch):
    """290,000 cells resolve 269 anchors; shares that are not held are the same."""
    rng = np.random.default_rng(13)
    n = 290_000
    batch = torch.from_numpy(rng.integers(0, 2, n))
    Z = torch.from_numpy(rng.normal(size=(n, 2)).astype(np.float32)) + batch[:, None] * 0.5
    _, state = alignment.batch_unique_safe_align(Z, batch, torch.ones(n), 2, n_rounds=1, return_state=True)
    assert state["M_al"] == 269, f"{state['M_al']} anchors"

    centres = rng.normal(size=(12, 6)) * 2.0
    b = torch.from_numpy(rng.integers(0, 3, 6000))
    few = torch.from_numpy((centres[rng.integers(0, 12, 6000)] + 0.7 * rng.normal(size=(6000, 6)) + (rng.normal(size=(3, 6)) * 0.6)[b.numpy()]).astype(np.float32))
    whole = alignment.batch_unique_safe_align(few, b, torch.ones(6000), 3)
    monkeypatch.setattr(alignment, "_HELD", 0)
    assert (alignment.batch_unique_safe_align(few, b, torch.ones(6000), 3) - whole).abs().max() < 1e-4


@pytest.mark.parametrize("kind", ["csr", "csc"])
def test_packed_counts_of_a_file_are_the_counts(tmp_path, monkeypatch, kind):
    pytest.importorskip("anndata")
    import anndata as ad

    packed = getattr(matrix, "CompactCSR", None)
    assert packed is not None, "there are no packed counts"
    rng = np.random.default_rng(14)
    P = _profiles(3, 200, 30, 0.3, rng)
    lane = rng.integers(0, 3, 900)
    X = _droplets(P, np.arange(860) % 3, rng.integers(0, 3, (40, 2)), 900.0, rng)
    X.data[:12] = [255, 254, 256, 70_000, 1, 2] * 2
    a = ad.AnnData(X=X if kind == "csr" else X.tocsc(), obs={"lane": np.array(["b", "c", "a"])[lane]})
    a.obs_names, a.var_names = [f"c{i}" for i in range(a.n_obs)], [f"g{i}" for i in range(a.n_vars)]
    a.obsm["shown"], a.varm["load"], a.uns["note"] = rng.normal(size=(a.n_obs, 2)), rng.normal(size=(a.n_vars, 2)), {"by": "us"}
    a.obsp["near"], a.layers["twice"], a.raw = sp.eye(a.n_obs, format="csr"), X * 2, a
    a.write_h5ad(tmp_path / "a.h5ad")

    monkeypatch.setattr(packed, "WINDOW", 700)
    results = []
    for large in (10**12, 1):
        monkeypatch.setattr(model, "_LARGE", large)
        results.append(Meniscus(device="cpu", seed=0).fit_transform(tmp_path / "a.h5ad", sample_key="lane"))
    usual, lean = results
    assert abs(lean.X[:] - usual.X).nnz == 0 and abs(lean.raw.X[:] - usual.raw.X).nnz == 0 and abs(lean.layers["twice"][:] - usual.layers["twice"]).nnz == 0
    for name in ("obsm", "varm", "obsp", "uns"):
        assert set(getattr(lean, name)) == set(getattr(usual, name)), name
    np.testing.assert_array_equal(lean.obsm["X_meniscus"], usual.obsm["X_meniscus"])
    np.testing.assert_array_equal(lean.obs["meniscus_doublet_prob"], usual.obs["meniscus_doublet_prob"])
    assert abs(lean.layers["meniscus_clean"] - usual.layers["meniscus_clean"]).nnz == 0
    lean.write_h5ad(tmp_path / "b.h5ad")
    assert abs(ad.read_h5ad(tmp_path / "b.h5ad").X - usual.X).nnz == 0


def test_what_cannot_be_packed_is_left_to_the_usual_reader(tmp_path):
    h5py = pytest.importorskip("h5py")
    packed = getattr(matrix, "CompactCSR", None)
    assert packed is not None, "there are no packed counts"

    def read(start, column, x):
        with h5py.File(tmp_path / "x.h5", "w") as f:
            g = f.create_group("X")
            g.attrs["encoding-type"], g.attrs["shape"] = "csr_matrix", [2, 5]
            g["data"], g["indices"], g["indptr"] = np.array(x), np.array(column), np.array(start)
            return packed.from_h5_group(g)

    out_of_order = read([0, 3, 5], [4, 0, 2, 3, 1], [1.0, 300, 2, 900, 3])
    np.testing.assert_array_equal(out_of_order.tocsr().toarray(), [[300, 0, 2, 0, 1], [0, 3, 0, 900, 0]])
    assert read([0, 2, 3], [1, 1, 0], [1.0, 2, 3]) is None                     # one place twice
    assert read([0, 2, 3], [1, 2, 0], [1.0, 0, 3]) is None                     # a zero
    assert read([0, 2, 3], [1, 2, 0], [1.0, 0.5, 3]) is None                   # no whole number
    assert read([0, 2, 3], [1, 2, 0], [1.0, 1, 1]) is None                     # presence


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("form", ["log1p", "presence"])
def test_one_cell_type_of_any_depth_has_no_structure(form):
    """Depths differ twentyfold, and nothing else."""
    rng = np.random.default_rng(500)
    p = rng.lognormal(-1.0, 1.2, 500)
    X = sp.csr_matrix(rng.poisson(np.exp(np.linspace(np.log(250.0), np.log(5000.0), 900))[:, None] * p / p.sum()).astype(np.float32))
    total = np.asarray(X.sum(1)).ravel()
    X.data = np.log1p(X.data * (1e4 / np.repeat(total, np.diff(X.indptr)))).astype(np.float32) if form == "log1p" else np.ones_like(X.data)
    out = Meniscus(device="cpu", seed=0).fit_transform(X)
    assert out["K_star"] == 0 and not out["predicted_doublet"].any(), f"{out['K_star']} components, {out['predicted_doublet'].sum()} doublets"
    assert abs(out["X_clean"] - X).nnz == 0


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_presence_of_a_cell_is_embedded_alike_alone_and_among_others():
    X = _organism(4, 600, 300, 20, 400.0, 0.1, 15)
    X.data[:] = 1.0
    m = Meniscus(device="cpu", seed=0)
    Z = m.fit_transform(X)["Z"]
    assert Z.shape[1] == 3, f"{Z.shape[1]} components of 3"
    alone = np.concatenate([m.transform(X[i])["Z"] for i in range(5)])
    np.testing.assert_allclose(alone, m.transform(X)["Z"][:5], atol=1e-6)
    np.testing.assert_allclose(alone, Z[:5], atol=1e-4)


def test_neighbours_in_a_tree_are_the_nearest():
    tree = getattr(dbl, "_kdtree_knn", None)
    assert tree is not None, "there is no k-d tree"
    X = torch.from_numpy(np.random.default_rng(16).normal(size=(3000, 5)).astype(np.float32))
    own = torch.arange(3000)
    own[::3] = -1
    far, at = tree(X, X, 9, own)
    want, _ = dbl._gpu_batched_knn_exact(X, X, 9, own)
    np.testing.assert_allclose(far.numpy(), want.numpy(), atol=2e-3)
    assert not (at == own[:, None]).any()


def test_a_model_saved_by_an_earlier_version_gives_what_it_gave():
    """Fitted and applied by v0.22.0 to droplets as deep as the fitted ones, shallower and deeper."""
    data = Path(__file__).parent / "data"
    said = np.load(data / "transformed_by_v0220.npz")
    Z = Meniscus.load(data / "fitted_by_v0220.npz", device="cpu").transform(sp.csr_matrix(said["X"].astype(np.float32)))["Z"]
    assert Z.shape == said["Z"].shape
    assert np.abs(Z - said["Z"]).max() < 1e-4, f"embedding is off by up to {np.abs(Z - said['Z']).max():.2f}"


# ---------------------------------------------------------------------------------------------- lineages told apart by chance


def _profile(genes: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).dirichlet(np.full(genes, 0.15))


@pytest.mark.parametrize("molecules", [(5_000, 8_000_000), (40_000, 8_000_000), (40_000, 80_000)])
def test_profiles_that_are_alike_lie_as_far_apart_as_expected(molecules):
    """However different the numbers of molecules are: the limit is the mean and three standard deviations of what chance does."""
    from meniscus._lineages import _divergence, _limit

    rng, p, apart, limit = np.random.default_rng(1), _profile(8000, 2), [], []
    for _ in range(60):
        x, y = (torch.from_numpy(rng.poisson(n * p)).double() for n in molecules)
        apart.append(float(_divergence(x / x.sum(), y / y.sum())))
        limit.append(float(_limit(x / x.sum(), x.sum(), y / y.sum(), y.sum())))
    assert abs(np.mean(limit) / (np.mean(apart) + 3 * np.std(apart)) - 1) < 0.05


def test_a_rare_cell_type_is_a_lineage_and_its_two_halves_are_one():
    """Thirty cells beside three thousand, that share nine tenths of their RNA with them."""
    from meniscus._lineages import merged_lineages

    rng = np.random.default_rng(3)
    common, own, other = _profile(6000, 4), _profile(6000, 5), _profile(6000, 6)
    counts = torch.from_numpy(np.stack([rng.poisson(n * p) for n, p in ((8e6, 0.75 * common + 0.25 * other), (4e4, 0.75 * common + 0.25 * own), (8e4, 0.75 * common + 0.25 * own))])).double()
    assert merged_lineages(counts, counts.sum(1)).tolist() == [0, 1, 1]
    # with a weight of 1/4 for each cell there are a quarter of the counts, but no less is known
    assert merged_lineages(counts / 4, counts.sum(1) / 16).tolist() == [0, 1, 1]


def test_a_cluster_of_doublets_is_no_lineage_but_a_shallow_cell_type_between_two_others_is():
    from meniscus._lineages import no_bridges

    rng = np.random.default_rng(7)
    a, b = _profile(6000, 8), _profile(6000, 9)
    counts = torch.from_numpy(np.stack([rng.poisson(n * p) for n, p in ((8e6, a), (4e6, b), (2e5, 0.5 * a + 0.5 * b))])).double()
    cells = lambda depth: torch.tensor([8e6 / 8000, 4e6 / 6000, 2e5 / depth])
    assert no_bridges(counts, counts.sum(1), cells(14_000.0)).tolist() == [True, True, False]
    assert no_bridges(counts, counts.sum(1), torch.tensor([1000.0, 600.0, 100.0])).tolist() == [True, True, True]          # 2,000 molecules, and its parents 8,000 and 6,667


# ---------------------------------------------------------------------------------------------- the embedding alone


def _cells(seed: int = 21) -> sp.csr_matrix:
    return _organism(5, 700, 400, 20, 900.0, 0.1, seed)


def _as_inputs(X: sp.csr_matrix, folder: Path) -> dict:
    import anndata as ad

    from test_pbx import write_synthetic_pbx
    from test_workflow_p0 import _write_10x

    cells, genes = [f"c{i}" for i in range(X.shape[0])], [f"g{i}" for i in range(X.shape[1])]
    a = ad.AnnData(X=X.copy())
    a.obs_names, a.var_names = cells, genes
    a.write_h5ad(folder / "x.h5ad")
    write_synthetic_pbx(folder / "x.pbx", X, barcodes=cells, gene_names=genes)
    _write_10x(X, cells, genes, genes, ["Gene Expression"] * len(genes), folder / "mex", folder / "x.h5")
    return {
        "csr": X, "csc": X.tocsc(), "dense": X.toarray(), "AnnData": a, "h5ad": str(folder / "x.h5ad"), "backed": ad.read_h5ad(folder / "x.h5ad", backed="r"),
        "pbx": str(folder / "x.pbx"), "10x folder": str(folder / "mex"), "10x h5": str(folder / "x.h5"),
    }


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_the_embedding_alone_is_that_of_the_whole_from_every_input(tmp_path):
    X = _cells()
    whole = Meniscus(device="cpu", seed=0)
    Z = whole.fit_transform(X)["Z"]
    for name, data in _as_inputs(X, tmp_path).items():
        m = Meniscus(device="cpu", seed=0)
        got = m.fit_embed(data)
        assert isinstance(got, np.ndarray) and got.dtype == np.float32 and got.flags["C_CONTIGUOUS"] and got.shape == (700, 4), (name, got.shape)
        assert np.array_equal(got, Z), f"{name}: off by up to {np.abs(got - Z).max()}"
        assert m.K_star_ == 4 and np.array_equal(m.Z_ref_.numpy(), got), name


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_an_embedded_model_places_new_cells_and_survives_a_file(tmp_path):
    import anndata as ad

    X, Q = _cells(), _cells(22)[:40]
    m = Meniscus(device="cpu", seed=0)
    m.fit_embed(X)
    Z = m.transform(Q)["Z"]
    assert np.array_equal(np.concatenate([m.transform(Q[i])["Z"] for i in range(40)]), Z)
    m.save(tmp_path / "m.npz")
    assert np.array_equal(Meniscus.load(tmp_path / "m.npz", device="cpu").transform(Q)["Z"], Z)
    held = m.to_arrays()
    assert all(isinstance(v, str) or (isinstance(v, np.ndarray) and v.dtype != object) for v in held.values())
    a = ad.AnnData(X=X)
    a.uns["embed"] = held
    a.write_h5ad(tmp_path / "a.h5ad")
    assert np.array_equal(Meniscus.from_arrays(ad.read_h5ad(tmp_path / "a.h5ad").uns["embed"], device="cpu").transform(Q)["Z"], Z)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_batches_are_aligned_in_the_embedding_alone():
    import anndata as ad

    X = _cells()
    batch = np.array(["a", "b"])[np.arange(700) // 5 % 2]
    X = X.tolil()
    X[np.flatnonzero(batch == "b")[:, None], np.arange(100, 130)] = 9.0
    X = sp.csr_matrix(X, dtype=np.float32)
    a = ad.AnnData(X=X, obs={"lane": batch})
    m = Meniscus(device="cpu", seed=0)
    Z = m.fit_embed(a, batch="lane")
    assert np.array_equal(Z, Meniscus(device="cpu", seed=0).fit_embed(X, batch=batch)) and "X_meniscus" not in a.obsm
    raw = m.spec_state_["Z"].numpy()
    apart = lambda z: np.linalg.norm(z[batch == "a"].mean(0) - z[batch == "b"].mean(0)) / z.std()
    assert apart(Z) < 0.2 * apart(raw)
    Meniscus(device="cpu", seed=0).fit_embed(a, batch="lane", copy=False)
    assert np.array_equal(a.obsm["X_meniscus"], Z) and not a.obs["meniscus_is_empty"].any()
    with pytest.raises(TypeError):
        m.fit_embed(X, batch="lane")


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("form", ["poisson", "negative binomial", "log1p", "presence"])
def test_the_embedding_of_cells_alike_has_no_column(form):
    rng = np.random.default_rng(31)
    mean = rng.lognormal(7.5, 0.4, 900)[:, None] * rng.dirichlet(np.full(500, 0.4))
    x = rng.poisson(mean * (rng.gamma(4.0, 0.25, mean.shape) if form == "negative binomial" else 1.0)).astype(np.float32)
    x = np.log1p(x / x.sum(1, keepdims=True) * 1e4).astype(np.float32) if form == "log1p" else (x > 0).astype(np.float32) if form == "presence" else x
    Z = Meniscus(device="cpu", seed=0).fit_embed(sp.csr_matrix(x))
    assert Z.shape == (900, 0) and Z.dtype == np.float32


def test_genes_of_which_chance_draws_nothing_do_not_look_like_a_component():
    """Of 2,700 genes one molecule each is expected in all cells together, so that a third are never drawn: they say nothing."""
    cells, rng = 17_000, np.random.default_rng(41)
    depth = torch.from_numpy(rng.lognormal(4.5, 0.7, cells)).float()
    share = np.r_[rng.dirichlet(np.full(300, 1.0)), np.full(2700, 1.0 / float(depth.sum()))]
    room = {"hold": True} if "hold" in inspect.signature(spectral._sample_exact_nb_null_edges).parameters else {}
    edge = lambda genes: spectral._sample_exact_nb_null_edges(depth, torch.from_numpy(share[:genes]).float(), torch.full((genes,), 10.0), torch.ones(genes), 10.0, cells, genes, **room)[0]
    # The largest component that chance makes of 3,000 genes is 1 + sqrt(3000 / 17000) = 1.4 times the noise of one gene.
    top = edge(3000)
    assert top < 2.0, f"the largest component of chance is {top:.1f} times the noise of one gene"


def test_the_margin_over_chance_shrinks_with_the_size_of_the_data():
    """40,000 cells resolve a component 5 % above the edge of noise, 100 do not."""
    S = torch.tensor([5.0, 1.05, 1.0])
    assert spectral._stand_out(S, 1.0, 1.0, 40_000, 2000) == 2
    assert spectral._stand_out(S, 1.0, 1.0, 100, 100) == 1
    assert spectral._stand_out(torch.tensor([1.07, 1.0]), 1.0, 1.0, 40_000, 2000) == 0          # the first component depends on depth, too


def test_the_chance_that_a_type_does_not_make_a_gene_is_never_above_one():
    """However strongly counts speak for it, and before all genes have settled how often it happens: above one, a type's own RNA would be negative."""
    rng = np.random.default_rng(7)
    ground = amb._Ground.__new__(amb._Ground)
    most = 0.0
    for n in (1, 2, 5, 50, 2000):
        for share in (0.0, 0.01, 0.5, 0.999):
            for sure in (1e-9, 1e-3, 0.5, 1 - 1e-3, 1 - 1e-9):
                told = torch.from_numpy(rng.normal(20.0, 30.0, n))
                most = max(most, float(ground._inherited(told, torch.full((n,), sure, dtype=torch.float64), share).max()))
    assert most <= 1.0 + 1e-12, f"a chance of {most:.6f}"


def test_presence_of_genes_in_many_cells_alike_has_no_component():
    """20,000 cells of one type, of which only is known which genes they show: what chance makes is found as exactly in the null as in the data."""
    rng = np.random.default_rng(1)
    p, depth = rng.dirichlet(np.full(400, 2.0)), rng.lognormal(np.log(200.0), 0.45, 20_000)
    X = sp.vstack([sp.csr_matrix((rng.poisson(d[:, None] * p) > 0).astype(np.float32)) for d in np.array_split(depth, 5)], format="csr")
    found = spectral._binary_cloglog_svd(RowBlockMatrix(X, device=torch.device("cpu")), None, 1, None, True, 0)["K_star"]
    assert found == 0, f"{found} components in noise"


@pytest.mark.parametrize("depth", [2_000.0, 1e12])
def test_a_draw_of_deep_cells_takes_no_more_than_the_cells_and_has_the_right_law(depth):
    """A million million molecules in each cell are not drawn one by one; mean, variance and zeros are those of the law at any depth."""
    from scipy.stats import nbinom

    cells, share, theta = 40_000, np.array([0.9, 0.0997, 3e-4]), np.array([3.0, 40.0, 8.0])
    row, gene, count = spectral._draw_nb(torch.full((cells,), depth), torch.from_numpy(share), torch.from_numpy(theta), (0, 1, 2))
    X = np.zeros((cells, 3))
    X[row, gene] = count
    mean = depth * share
    spread = np.sqrt(mean + mean**2 / theta)
    assert (np.abs(X.mean(0) - mean) < 5 * spread / math.sqrt(cells)).all()
    assert np.allclose(X.std(0) / spread, 1, atol=0.05)
    assert np.allclose((X == 0).mean(0), nbinom.pmf(0, theta, theta / (theta + mean)), atol=0.012)


def test_the_counts_of_a_sample_are_held_while_it_is_worked_on():
    """A matrix in several pieces gives a sample as one, exactly, and does not read it again as long as it is asked for."""
    rng = np.random.default_rng(3)
    X = sp.random(900, 70, 0.3, "csr", dtype=np.float32, random_state=rng, data_rvs=lambda n: rng.integers(1, 9, n).astype(np.float32))
    mat = RowBlockMatrix(X, device=torch.device("cpu"), max_block_nnz=4_000)
    for first, last in ((100, 620), (620, 900)):
        ptr, col, val = held = mat.sample_csr_device(first, last)
        got = sp.csr_matrix((val.numpy(), col.numpy(), ptr.numpy()), shape=(last - first, 70))
        assert (got != X[first:last]).nnz == 0 and got.nnz == X[first:last].nnz
        assert mat.sample_csr_device(first, last) is held
    mat.clear_cache()
    assert mat._held_sample is None


def test_the_doublets_that_calibrate_count_as_the_natural_sample_they_are(monkeypatch):
    """A bank smaller than the full synthetic set favours rare states, and its weights undo that; its first doublets, which only calibrate, are drawn naturally and must not be weighted a second time."""
    rng, n, seen, states = np.random.default_rng(0), 12_000, [], []
    kind = rng.choice(4, n, p=[0.85, 0.05, 0.05, 0.05])
    P = _profiles(4, 300, 20, 1.0, rng)
    X = sp.vstack([sp.csr_matrix(rng.poisson(1500.0 * P[k]).astype(np.float32)) for k in np.array_split(kind, 6)], format="csr")
    parents, calibrate = dbl._first_parents, dbl._calibrate_bls_in_support

    def first_parents(p_w, state, cw, *rest):
        found = parents(p_w, state, cw, *rest)
        states.append((state[found[0]].numpy(), (cw / cw.sum()).numpy(), found[1][-1] is not None))
        return found

    def calibrated(*args, syn_weights=None, **kw):
        seen.append((syn_weights, list(states)))
        states.clear()
        return calibrate(*args, syn_weights=syn_weights, **kw)

    monkeypatch.setattr(dbl, "_first_parents", first_parents)
    monkeypatch.setattr(dbl, "_calibrate_bls_in_support", calibrated)
    Meniscus(device="cpu", seed=0).fit_transform(X, materialize_clean=False)
    assert any(thinned for _, banks in seen for *_, thinned in banks), "no bank was smaller than the full set"
    for weights, banks in seen:
        each = len(weights) // len(banks)
        first = np.concatenate([state[:each] for state, *_ in banks])
        share, natural = np.bincount(first, weights, len(banks[0][1])) / weights.sum(), banks[0][1]
        error = np.sqrt(natural * (1 - natural) * (weights**2).sum()) / weights.sum()
        assert (np.abs(share - natural) < 5 * error).all(), (share, natural)


def _presence_of_two_batches(types_of_b, seed: int = 0, types: int = 4):
    """Which genes are seen, in two batches that detect a third of the genes very differently; the second batch has the types ``types_of_b``."""
    ad = pytest.importorskip("anndata")
    rng, n = np.random.default_rng(seed), 1200
    batch = np.arange(n) % 2
    kind = np.where(batch == 0, rng.integers(0, min(types, 3), n), np.asarray(types_of_b)[rng.integers(0, len(types_of_b), n)])
    rate = 250.0 * _profiles(types, 300, 25, 1.0, rng)[kind]
    rate[:, 200:] *= np.where(batch == 0, 1.0, np.where(np.arange(100)[:, None] % 2 == 0, 3.0, 0.35)).T
    return ad.AnnData(sp.csr_matrix((rng.poisson(rate) > 0).astype(np.float32)), obs={"lane": batch.astype(str)}), batch, kind


@pytest.mark.parametrize("types_of_b", [(0, 1, 2), (0, 1, 2, 3)], ids=["same types", "one type more"])
def test_presence_of_two_batches_is_placed_again_where_it_was(types_of_b):
    """Presence data of several batches: ``transform`` of the cells of the fit gives their coordinates, and a type that one batch alone has stays apart."""
    a, batch, kind = _presence_of_two_batches(types_of_b)
    m = Meniscus(device="cpu", seed=0)
    Z = m.fit_transform(a, batch_key="lane", copy=True, materialize_clean=False).obsm["X_meniscus"]
    again = m.transform(a.copy(), batch_key="lane").obsm["X_meniscus"]
    assert np.abs(again - Z).max() < 1e-4
    nearest = ((again[:, None] - Z[None]) ** 2).sum(-1).argmin(1)
    assert (nearest == np.arange(len(Z))).all()
    near = np.argsort(((Z[:, None] - Z[None]) ** 2).sum(-1), axis=1)[:, 1:16]
    assert (kind[near] == kind[:, None]).mean() > 0.95
    assert (batch[near] != batch[:, None])[kind < 3].mean() > 0.35, "cells of one type lie apart by batch"


def test_presence_of_one_type_in_two_batches_has_no_component():
    """Batches that detect genes differently are no structure: they do not make a component."""
    a, *_ = _presence_of_two_batches((0,), types=1)
    assert Meniscus(device="cpu", seed=0).fit_embed(a, batch="lane").shape[1] == 0
