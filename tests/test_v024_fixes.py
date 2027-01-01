"""What v0.24.0 mends."""
import numpy as np
import pytest
import scipy.sparse as sp
import torch

from meniscus import Meniscus


@pytest.mark.parametrize("streamed", [False, True])
def test_a_cell_in_which_nothing_is_present_is_placed_where_the_fit_put_it(streamed):
    rng = np.random.default_rng(0)
    kind = np.arange(900) % 3
    chance = rng.uniform(0.02, 0.4, (3, 300))
    X = (rng.random((900, 300)) < chance[kind]).astype(np.float32)
    X[[0, 17, 450]] = 0
    model = Meniscus(device="cpu", seed=0)
    fitted = np.asarray(model.fit_transform(sp.csr_matrix(X))["Z"])
    assert fitted.shape[1] >= 1
    placed = np.asarray(model.transform(sp.csr_matrix(X))["Z"])
    assert np.abs(placed - fitted).max() < 1e-5
    alone = np.asarray(model.transform(sp.csr_matrix(X[17:18]))["Z"])
    assert np.abs(alone - fitted[17]).max() < 1e-5


def test_systems_of_many_cell_types_are_solved_on_one_thread(monkeypatch):
    """78 cell types make systems of 156 unknowns, several at once: on many threads MKL gave pivots of 10^9 (300,000 cells, 16 threads)."""
    from meniscus import _ambient
    before, seen, solve = torch.get_num_threads(), [], torch.linalg.solve
    monkeypatch.setattr(torch.linalg, "solve", lambda A, b: seen.append(torch.get_num_threads()) or solve(A, b))
    try:
        torch.set_num_threads(16)
        rng = torch.Generator().manual_seed(0)
        half = torch.randn(5, 156, 200, dtype=torch.float64, generator=rng)
        matrix, right = half @ half.mT, torch.randn(5, 156, dtype=torch.float64, generator=rng)
        for _ in range(20):
            found = _ambient._solved(matrix, right)
            assert float(((matrix @ found[..., None])[..., 0] - right).abs().max()) < 1e-6
        assert set(seen) == {1} and torch.get_num_threads() == 16
    finally:
        torch.set_num_threads(before)


def test_what_chance_makes_is_searched_until_its_largest_component_is_found(monkeypatch):
    """Without structure thousands of singular values lie within one percent.  A search for two of them ended 0.3 % below the largest, more than the margin at 60,000 cells, and noise was taken for components."""
    from meniscus import _spectral
    search, least = _spectral._fused_block_krylov_ata_svd, []

    def compared(ata, genes, rank, device, gen, **how):
        found = search(ata, genes, rank, device, gen, **how)
        wide = search(ata, genes, 250, device, torch.Generator().manual_seed(1), q_min=8)
        least.append(float((found[0][:2] / wide[0][:2]).min()))
        return found

    monkeypatch.setattr(_spectral, "_fused_block_krylov_ata_svd", compared)
    cells, genes = 20_000, 8_000
    _spectral._sample_exact_nb_null_edges(torch.full((cells,), 250.0), torch.full((genes,), 1 / genes), torch.full((genes,), 500.0), torch.ones(genes), 50.0, cells, genes, n_draws=1)
    assert len(least) == 1 and least[0] > 0.999, least


def test_no_median_is_taken_along_a_dimension():
    """A graphics card has no repeatable way to do that, and PyTorch warns of it at every call where repeatable results are asked for."""
    seen = []

    class Watch(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if getattr(func, "__name__", "") in ("median", "nanmedian") and not isinstance(out, torch.Tensor):
                seen.append(func)
            return out

    rng = np.random.default_rng(0)
    profile = rng.dirichlet(np.full(200, 0.3), 3)
    X = rng.poisson(profile[np.arange(400) % 3] * 1500 + rng.random(200) * 0.05).astype(np.float32)
    batch = np.arange(400) % 2
    model_ = Meniscus(device="cpu", seed=0)
    with Watch():
        model_.fit_transform(sp.csr_matrix(X), batch_idx=batch)
        model_.transform(sp.csr_matrix(X[:50]), batch_idx=batch[:50])
        model_.transform(sp.csr_matrix(X[:50]))
        model_.transform(sp.csr_matrix(X[:50]), unseen_batch=True)
    assert not seen


def _soup_of_marker_genes(seed, share, cells=(300, 300, 300), lanes=None, genes=1200):
    """Three cell types with 40 marker genes each, and soup made of all cells: counts, native counts, types, what is in the soup."""
    rng = np.random.default_rng(seed)
    level = np.tile(rng.normal(0, 1.3, genes), (3, 1)) + rng.normal(0, 0.3, (3, genes))
    marker = np.full(genes, -1)
    marker[:120] = np.arange(120) % 3
    level[:, :120] -= 8
    level[marker[:120], np.arange(120)] += 9.5
    profile = np.exp(level) / np.exp(level).sum(1, keepdims=True)
    kind = np.repeat(np.arange(3), cells)
    own = rng.poisson(profile[kind] * 3000 * np.exp(0.4 * rng.standard_normal(len(kind)))[:, None])
    soup = own.sum(0) / own.sum()
    counts = own + rng.poisson(soup * share / (1 - share) * 3000 * np.exp(0.2 * rng.standard_normal(len(kind)))[:, None])
    foreign = (marker[None] >= 0) & (marker[None] != kind[:, None])
    return counts, own, foreign, soup


def _removed(counts, clean, where):
    return 1 - clean[where].sum() / counts[where].sum()


def test_soup_that_is_two_fifths_of_all_rna_is_removed():
    """The more soup, the more alike all types look: types were taken for one because their profiles lay less than a fixed distance apart, and all soup stayed (v0.23.0)."""
    counts, own, foreign, _ = _soup_of_marker_genes(0, 0.4)
    clean = Meniscus(device="cpu", seed=0).fit_transform(sp.csr_matrix(counts.astype(np.float32)))["X_clean"].toarray()
    assert _removed(counts, clean, foreign) > 0.8
    assert clean.sum() > 0.8 * own.sum()


def test_empty_droplets_of_other_samples_do_no_harm():
    """Empty droplets that hold other RNA than the cells' soup were believed whatever the cells said, and all soup stayed (v0.23.0)."""
    ad = pytest.importorskip("anndata")
    counts, own, foreign, soup = _soup_of_marker_genes(1, 0.2, (700, 150, 50))
    rng = np.random.default_rng(2)
    other = _soup_of_marker_genes(1, 0.2, (50, 150, 700))[3]          # the same types in other shares
    empty = lambda profile, n: rng.poisson(profile * 120 * np.exp(0.5 * rng.standard_normal(n))[:, None])
    both = ad.AnnData(sp.csr_matrix(np.vstack([empty(soup, 1500), empty(other, 1500)]).astype(np.float32)))
    clean = {}
    for name, given in (("none", None), ("both", both)):
        out = Meniscus(device="cpu", seed=0).fit_transform(ad.AnnData(sp.csr_matrix(counts.astype(np.float32))), empty_adata=given, copy=True)
        clean[name] = out.layers["meniscus_clean"].toarray()
    alone, given = (_removed(counts, clean[name], foreign) for name in ("none", "both"))
    assert alone > 0.7 and given > alone - 0.05


@pytest.mark.parametrize("cells, genes, molecules, spread, seed", [(250, 120, 800, 0.5, 0), (250, 120, 800, 0.5, 1), (2000, 120, 800, 0.5, 2), (1500, 2000, 3000, 0.5, 3)])
def test_depth_alone_marks_no_cell_as_empty(cells, genes, molecules, spread, seed):
    """Depths of one group of cells were split in two, and the shallow half was marked as empty."""
    from meniscus._occupancy import estimate_sample_occupancy
    rng = np.random.default_rng(seed)
    rates = rng.gamma(0.7, 1.0, genes)
    X = rng.poisson((molecules * np.exp(spread * rng.standard_normal(cells)))[:, None] * rates / rates.sum())
    held, evidence = estimate_sample_occupancy(sp.csr_matrix(X.astype(np.float32)), torch.device("cpu"))
    assert evidence < 0 and (held > 0.5).all()


@pytest.mark.parametrize("genes, molecules, empty", [(2000, 3000, 200), (120, 800, 40)])
def test_empty_droplets_are_still_found(genes, molecules, empty):
    from meniscus._occupancy import estimate_sample_occupancy
    rng = np.random.default_rng(0)
    rates = rng.gamma(0.7, 1.0, genes) * np.exp(1.5 * rng.standard_normal((5, genes)))
    rates /= rates.sum(1, keepdims=True)
    cells = rng.poisson((molecules * np.exp(0.5 * rng.standard_normal(800)))[:, None] * rates[rng.integers(0, 5, 800)])
    soup = rng.poisson((empty * np.exp(0.4 * rng.standard_normal(800)))[:, None] * cells.sum(0) / cells.sum())
    held, evidence = estimate_sample_occupancy(sp.csr_matrix(np.vstack([cells, soup]).astype(np.float32)), torch.device("cpu"))
    assert evidence > 0 and (held[:800] > 0.5).all() and (held[800:] < 0.5).all()


def test_shallow_cells_of_one_type_with_soup_are_not_empty_droplets():
    """Shallow cells hold relatively more of the soup, so the deep ones differ from what is typical, by little.  Each deep droplet must show that it is a cell."""
    from meniscus._occupancy import estimate_sample_occupancy
    for seed in range(4):
        rng = np.random.default_rng(seed)
        types = rng.gamma(0.7, 1.0, 2000) * np.exp(1.2 * rng.standard_normal((4, 2000)))
        types /= types.sum(1, keepdims=True)
        cells = rng.poisson(3000 * np.exp(0.5 * rng.standard_normal(2000))[:, None] * types[0]) + rng.poisson(300 * types.mean(0), (2000, 2000))
        assert estimate_sample_occupancy(sp.csr_matrix(cells.astype(np.float32)), torch.device("cpu"))[1] < 0
        empties = rng.poisson(300 * types.mean(0), (2000, 2000))
        held, evidence = estimate_sample_occupancy(sp.csr_matrix(np.vstack([rng.poisson(3000 * types[rng.integers(0, 4, 2000)]), empties]).astype(np.float32)), torch.device("cpu"))
        assert evidence > 0 and (held[:2000] > 0.5).all() and (held[2000:] < 0.5).all()
