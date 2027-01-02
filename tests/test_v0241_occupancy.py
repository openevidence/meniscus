"""Unfiltered matrices: every layer of empty droplets is found, and everything is fitted on the droplets that hold a cell."""
import numpy as np
import pytest
import scipy.sparse as sp
import torch

from meniscus import Meniscus
from meniscus._occupancy import estimate_sample_occupancy

GENES = 300


def _types(rng, n=4):
    rates = rng.gamma(0.7, 1.0, GENES) * np.exp(1.3 * rng.standard_normal((n, GENES)))
    return rates / rates.sum(1, keepdims=True)


def _unfiltered(seed, cells=400, pairs=40, soup=2000, stray=6000):
    """Cells, doublets, droplets that hold uneven soup, and barcodes with a stray molecule or two. Labels: the type, 4 for doublets, -1 without a cell."""
    rng = np.random.default_rng(seed)
    rates = _types(rng)
    kind = rng.integers(0, 4, cells)
    first = rng.integers(0, 4, pairs)
    second = (first + rng.integers(1, 4, pairs)) % 4
    uneven = rng.dirichlet(rates.mean(0) * 300, soup)
    parts = [
        rng.poisson(1800 * np.exp(0.25 * rng.standard_normal(cells))[:, None] * rates[kind]),
        rng.poisson(1800 * (rates[first] + rates[second])),
        rng.poisson(35 * np.exp(0.4 * rng.standard_normal(soup))[:, None] * uneven),
        rng.poisson(1.2 * rates.mean(0), (stray, GENES)),
    ]
    label = np.r_[kind, np.full(pairs, 4), np.full(soup + stray, -1)]
    order = rng.permutation(len(label))
    return sp.csr_matrix(np.vstack(parts).astype(np.float32))[order], label[order]


def _held(counts, sample=None):
    weight, evidence = estimate_sample_occupancy(counts, torch.device("cpu"), sample)
    return weight, evidence


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_every_layer_of_empty_droplets_is_found(seed):
    """One split told barcodes with a stray molecule from all others, and the droplets with soup were kept as cells."""
    counts, label = _unfiltered(seed)
    weight, evidence = _held(counts)
    kept = weight >= 0.5
    assert evidence > 0 and kept[label >= 0].mean() > 0.99 and (label[kept] >= 0).mean() > 0.99
    again, _ = _held(counts[kept])
    assert (again >= 0.5).all()


@pytest.mark.parametrize("genes, depth, ratio", [(120, 1000, 1.4), (800, 5000, 1.4), (800, 2000, 2.0), (800, 2000, 3.0)])
def test_cells_of_two_depths_are_not_taken_for_cells_and_empty_droplets(genes, depth, ratio):
    """Two batches, or cells and doublets, have depths apart from each other; the shallow ones show as clearly that they are cells."""
    for seed in range(3):
        rng = np.random.default_rng(seed)
        rates = np.full((3, genes), 0.01)
        for k in range(3):
            rates[k, k * genes // 3:(k + 1) * genes // 3] = 5.0
        rates *= np.exp(0.5 * rng.standard_normal((3, genes)))
        rates /= rates.sum(1, keepdims=True)
        kind, deep = rng.integers(0, 3, 1200), rng.random(1200) < 0.25
        cells = rng.poisson(depth * np.where(deep, ratio, 1.0)[:, None] * rates[kind])
        weight, _ = _held(sp.csr_matrix(cells.astype(np.float32)))
        assert (weight >= 0.5).all()
        soup = rng.poisson(30, 3000)[:, None] * rates[kind].mean(0)
        both = sp.csr_matrix(np.vstack([cells, rng.poisson(soup)]).astype(np.float32))
        weight, _ = _held(both)
        assert (weight[:1200] >= 0.5).mean() > 0.99 and (weight[1200:] < 0.5).mean() > 0.99


def test_samples_are_split_apart_from_each_other():
    (a, label_a), (b, label_b) = _unfiltered(3), _unfiltered(4, stray=0)
    sample = np.r_[np.zeros(a.shape[0], int), np.ones(b.shape[0], int)]
    order = np.random.default_rng(0).permutation(len(sample))
    weight, _ = _held(sp.vstack([a, b], format="csr")[order], sample[order])
    alone = np.r_[_held(a)[0], _held(b)[0]][order]
    np.testing.assert_allclose(weight, alone, rtol=0, atol=1e-9)
    assert ((weight >= 0.5) == (np.r_[label_a, label_b][order] >= 0)).mean() > 0.999


@pytest.mark.parametrize("fold", [5, 10])
def test_shallow_cells_are_kept_with_and_without_empty_droplets(fold):
    """A type of small cells lies in a depth group of its own; what its droplets hold shows that they are cells."""
    counts, label = _unfiltered(5, pairs=0)
    rng = np.random.default_rng(0)
    small = np.repeat(label == 2, np.diff(counts.indptr))
    counts.data[small] = rng.binomial(counts.data[small].astype(int), 1 / fold)
    counts.eliminate_zeros()
    assert (_held(counts[label >= 0])[0] >= 0.5).all()
    weight, _ = _held(counts)
    depth = np.asarray(counts.sum(1)).ravel()
    lost = (label >= 0) & (weight < 0.5)
    assert lost.mean() < 0.001 and depth[lost].max(initial=0) <= depth[label < 0].max()          # only cells that hold no more than soup does
    assert (weight[label < 0] < 0.5).mean() > 0.99


def test_embedding_doublets_and_reference_are_those_of_the_cells_alone():
    """The embedding, the doublets and the reference for new cells were fitted on droplets marked as empty, too."""
    counts, label = _unfiltered(7, cells=600, pairs=60)
    hidden = label == 3
    given, label = counts[~hidden], label[~hidden]
    with pytest.warns(UserWarning, match="likely empty barcodes"):
        model = Meniscus(device="cpu", seed=0)
        out = model.fit_transform(given)
    kept = out["occupancy_weights"] >= 0.5
    assert (kept == (label >= 0)).mean() > 0.999
    other = Meniscus(device="cpu", seed=0)
    alone = other.fit_transform(given[kept])
    assert out["Z"].shape[1] == alone["Z"].shape[1]
    np.testing.assert_allclose(out["Z"][kept], alone["Z"], rtol=0, atol=1e-3 * np.abs(alone["Z"]).max())

    called, called_alone = out["doublet_prob"] >= 0.5, alone["doublet_prob"] >= 0.5
    assert called_alone[label[kept] == 4].sum() > 20                            # or there is nothing to compare
    assert (called[kept] != called_alone).mean() < 0.02 and not called[~kept].any()
    assert np.isfinite(out["doublet_log_bf"]).all() and out["doublet_log_bf"][~kept].max() < 0

    new = counts[hidden]
    far, far_alone = (m.transform(new)["ood_distance"] for m in (model, other))
    np.testing.assert_allclose(far, far_alone, rtol=0.02)


@pytest.mark.parametrize("batches", [1, 2])
def test_fit_embed_transform_and_files_agree_on_an_unfiltered_matrix(tmp_path, batches):
    counts, label = _unfiltered(7)
    batch = None if batches == 1 else np.array(["a", "b"])[np.arange(len(label)) % 2]
    model = Meniscus(device="cpu", seed=0)
    Z = model.fit_embed(counts, batch=batch)
    if batches == 1:
        np.testing.assert_array_equal(Meniscus(device="cpu", seed=0).fit_transform(counts)["Z"], Z)
    # Aligned batches are placed by a fixed point, which the fit comes near to: no nearer for cells, and exactly for empty droplets.
    again, kept = model.transform(counts, batch_idx=batch)["Z"], model.occupancy_ >= 0.5
    np.testing.assert_allclose(again[kept], Z[kept], rtol=0, atol=0 if batches == 1 else 1e-3 * np.abs(Z[kept]).max())
    np.testing.assert_array_equal(again[~kept], Z[~kept])
    copies = Meniscus.load(model.save(tmp_path / "model"), device="cpu"), Meniscus.from_arrays(model.to_arrays(), device="cpu")
    for query in (dict(batch_idx=None if batch is None else batch[:900]), {}, dict(unseen_batch=True)):
        first = model.transform(counts[:900], **query)
        assert np.isfinite(first["Z"]).all() and np.isfinite(first["ood_distance"]).all()
        for copy in copies:
            again = copy.transform(counts[:900], **query)
            np.testing.assert_array_equal(again["Z"], first["Z"])
            np.testing.assert_array_equal(again["ood_distance"], first["ood_distance"])


def test_saved_index_of_a_large_reference_points_to_the_cells():
    """The search index that a large reference gets counts the droplets with a cell only, in memory and in a file."""
    from meniscus._doublet import build_ivf_index

    counts, label = _unfiltered(8)
    model = Meniscus(device="cpu", seed=0)
    model.fit_embed(counts)
    cells = model._reference_cells()
    assert len(cells) == int((model.occupancy_ >= 0.5).sum()) < counts.shape[0]
    model._ivf_z_ref_ = build_ivf_index(model.Z_ref_[cells], seed=0)
    copy = Meniscus.from_arrays(model.to_arrays(), device="cpu")
    torch.testing.assert_close(copy._ivf_z_ref_["X_ref_ord"], model._ivf_z_ref_["X_ref_ord"], rtol=0, atol=0)
    np.testing.assert_array_equal(copy.transform(counts[:900])["ood_distance"], model.transform(counts[:900])["ood_distance"])
