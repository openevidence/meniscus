"""What pipelines rely on: a soup of its own for every lane, unfiltered matrices, whole counts, thread control, streamed output, 10x input."""
from __future__ import annotations

import gzip
import subprocess
import sys
import warnings

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.io
import scipy.sparse as sp
import torch

from meniscus import Meniscus
from meniscus.cli import main as cli_main


def _lane(rng, cells=160, empties=120, genes=100, soup=60.0, depth=1000.0):
    """Two cell types that share no gene, in one soup; also the empty droplets and what the cells made themselves."""
    P = np.zeros((2, genes))
    P[0, : genes // 2] = P[1, genes // 2 :] = 2.0 / genes
    kind = np.arange(cells) % 2
    own = rng.poisson(rng.lognormal(np.log(depth), 0.4, cells)[:, None] * P[kind])
    seen = own + rng.poisson(soup * P.mean(0), (cells, genes))
    return seen.astype(np.float32), rng.poisson(60.0 * P.mean(0), (empties, genes)).astype(np.float32), own, kind


def _adata(X, lane=None, prefix="c"):
    a = ad.AnnData(sp.csr_matrix(X), obs=pd.DataFrame(index=[f"{prefix}{i}" for i in range(X.shape[0])]))
    a.var_names = [f"g{i}" for i in range(X.shape[1])]
    if lane is not None:
        a.obs["lane"] = lane
    return a


def _quiet(call, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return call(*args, **kwargs)


def _off_target_removed(X, C, kind):
    half = X.shape[1] // 2
    foreign = lambda M: M[kind == 0][:, half:].sum() + M[kind == 1][:, :half].sum()
    return 100.0 * (1.0 - foreign(sp.csr_matrix(C)) / foreign(sp.csr_matrix(X)))


def _cosine(a, b):
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


@pytest.fixture(scope="module")
def two_lanes():
    """Lane A shows genes 0 to 99 only and lane B genes 100 to 199."""
    rng = np.random.default_rng(3)
    (xa, ea, _, _), (xb, eb, _, _) = _lane(rng), _lane(rng)
    wide = lambda a, b: np.block([[a, np.zeros((len(a), 100), np.float32)], [np.zeros((len(b), 100), np.float32), b]])
    return (
        _adata(wide(xa, xb), ["A"] * len(xa) + ["B"] * len(xb)),
        _adata(wide(ea, eb), ["A"] * len(ea) + ["B"] * len(eb), "e"),
    )


# ------------------------------------------------------------------ every lane has its own empty droplets
def test_lanes_with_the_same_cells_in_different_soups_are_cleaned_each_of_its_own():
    """The soup of lane A comes from cell type 1 and that of lane B from type 2; pooled empty droplets would tell of neither."""
    rng = np.random.default_rng(3)
    P = np.zeros((2, 100))
    P[0, :50] = P[1, 50:] = 0.02
    kind, seen, empty, soups = np.arange(120) % 2, [], [], []
    for share in (0.99, 0.01):
        soup = share * P[0] * np.linspace(0.2, 1.8, 100) + (1 - share) * P[1] * np.linspace(1.8, 0.2, 100)
        soups.append(soup / soup.sum())
        seen.append(rng.poisson(rng.lognormal(np.log(800.0), 0.4, 120)[:, None] * P[kind]) + rng.poisson(30.0 * soups[-1], (120, 100)))
        empty.append(rng.poisson(60.0 * soups[-1], (300, 100)))
    m = Meniscus(device="cpu")
    out = _quiet(m.fit_transform, _adata(np.vstack(seen), np.repeat(["A", "B"], 120)), sample_key="lane", empty_adata=_adata(np.vstack(empty), np.repeat(["A", "B"], 300), "e"))
    found = m.p_amb_.double().numpy()
    assert _cosine(found[0], found[1]) < 0.05, _cosine(found[0], found[1])
    assert min(_cosine(f, s) for f, s in zip(found, soups)) > 0.97
    clean = out.layers["meniscus_clean"].toarray()
    for i, X in enumerate(seen):
        assert 0.8 < (X - clean[i * 120 : (i + 1) * 120]).sum() / (30.0 * 120) < 1.2


def test_every_lane_takes_its_own_empty_droplets(two_lanes, tmp_path):
    cells, empties = two_lanes
    shuffled = empties[np.random.default_rng(0).permutation(empties.n_obs)].copy()
    m = Meniscus(device="cpu")
    out = m.fit_transform(cells, sample_key="lane", empty_adata=shuffled, copy=True)
    soup = m.p_amb_.numpy()
    assert _cosine(soup[0], soup[1]) < 0.05
    assert soup[0, :100].sum() > 0.99 and soup[1, 100:].sum() > 0.99

    path = tmp_path / "b.h5ad"
    empties[empties.obs["lane"] == "B"].copy().write_h5ad(path)
    by_name = {"A": empties[empties.obs["lane"] == "A"].copy(), "B": path}
    same = Meniscus(device="cpu").fit_transform(cells, sample_key="lane", empty_adata=by_name, copy=True)
    assert (same.layers["meniscus_clean"] != out.layers["meniscus_clean"]).nnz == 0


def test_a_lane_without_empty_droplets_is_named_and_fitted_without(two_lanes):
    cells, empties = two_lanes
    only_a = empties[empties.obs["lane"] == "A"].copy()
    m = Meniscus(device="cpu")
    with pytest.warns(UserWarning, match=r"no droplets of 1 of 2 samples .*'B'"):
        out = m.fit_transform(cells, sample_key="lane", empty_adata=only_a, copy=True)
    assert np.isfinite(out.obs["meniscus_ambient_fraction"]).all()
    assert m.p_amb_[0, :100].sum() > 0.99


def test_empty_droplets_for_a_plain_matrix_and_for_repeated_gene_names():
    rng = np.random.default_rng(5)
    X, E, _, _ = _lane(rng)
    cells, empties = _adata(X), _adata(E, prefix="e")
    named = Meniscus(device="cpu").fit_transform(cells, empty_adata=empties, copy=True).layers["meniscus_clean"]
    with pytest.warns(UserWarning, match="column position"):
        plain = Meniscus(device="cpu").fit_transform(sp.csr_matrix(X), empty_adata=empties)["X_clean"]
    assert (plain != named).nnz == 0
    with pytest.raises(ValueError, match="same genes"):
        Meniscus(device="cpu").fit_transform(sp.csr_matrix(X), empty_adata=E[:, :50])

    # gene symbols that occur twice, told apart by accession, in another order
    names = [f"g{i // 2}" for i in range(X.shape[1])]
    ids = [f"ENSG{i}" for i in range(X.shape[1])]
    order = rng.permutation(X.shape[1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # anndata's own, on repeated names
        cells = ad.AnnData(sp.csr_matrix(X), var=pd.DataFrame({"gene_ids": ids}, index=names))
        empties = ad.AnnData(sp.csr_matrix(E[:, order]), var=pd.DataFrame({"gene_ids": np.array(ids)[order]}, index=np.array(names)[order]))
        twice = Meniscus(device="cpu").fit_transform(cells, empty_adata=empties, copy=True).layers["meniscus_clean"]
        assert (twice != named).nnz == 0
        # and without accessions, in the same order, the cells' names made unique already
        cells.var_names_make_unique()
        del cells.var["gene_ids"]
        empties = ad.AnnData(sp.csr_matrix(E), var=pd.DataFrame(index=names))
        again = Meniscus(device="cpu").fit_transform(cells, empty_adata=empties, copy=True).layers["meniscus_clean"]
        assert (again != named).nnz == 0


# ------------------------------------------------------------------ unfiltered matrices
def test_an_unfiltered_matrix_uses_its_own_empty_droplets():
    rng = np.random.default_rng(7)
    X, E, own, kind = _lane(rng, cells=240, empties=600)
    apart = Meniscus(device="cpu").fit_transform(_adata(X), empty_adata=_adata(E, prefix="e"), copy=True)
    together = _quiet(Meniscus(device="cpu").fit_transform, _adata(np.vstack([X, E])))
    empty = together.obs["meniscus_is_empty"].to_numpy()
    assert empty.dtype == bool and not empty[:240].any() and empty[240:].mean() > 0.95
    np.testing.assert_array_equal(empty, together.obs["meniscus_occupancy"].to_numpy() < 0.5)
    a, b = (_off_target_removed(X, C, kind) for C in (apart.layers["meniscus_clean"], together.layers["meniscus_clean"][:240]))
    assert a > 50.0 and abs(a - b) <= 2.0, (a, b)
    total = lambda C: 100.0 * (1.0 - C.sum() / X.sum())
    assert abs(total(apart.layers["meniscus_clean"]) - total(together.layers["meniscus_clean"][:240])) <= 2.0
    assert (together.layers["meniscus_clean"][240:][empty[240:]] != sp.csr_matrix(E[empty[240:]])).nnz == 0
    assert not apart.obs["meniscus_is_empty"].any()


@pytest.mark.parametrize("soup", [0.08, 0.0])
def test_empty_droplets_of_an_unfiltered_matrix_are_not_a_cell_type(soup):
    """Three types with common genes, ``soup`` molecules per own one: cells keep what they keep if the empty droplets come apart."""
    rng = np.random.default_rng(7)
    P = np.tile(rng.lognormal(-1.5, 0.7, 120), (3, 1))
    for k in range(3):
        P[:, k * 20 : k * 20 + 20] = 0.0
        P[k, k * 20 : k * 20 + 20] = rng.uniform(12.0, 28.0, 20)
    P /= P.sum(1, keepdims=True)
    kind, depth = rng.integers(0, 3, 150), rng.lognormal(np.log(1500.0), 0.45, 150)
    X = rng.poisson(depth[:, None] * P[kind]) + rng.poisson((depth * soup)[:, None] * P.mean(0))
    E = rng.poisson(rng.integers(20, 80, 400)[:, None] * P.mean(0))
    foreign = np.ones(X.shape, dtype=bool)
    for k in range(3):
        foreign[kind == k, k * 20 : k * 20 + 20] = False
    foreign[:, 60:] = False
    apart = _quiet(Meniscus(device="cpu").fit_transform, _adata(X), empty_adata=_adata(E, prefix="e"))
    out = _quiet(Meniscus(device="cpu").fit_transform, _adata(np.vstack([X, E])))
    a, b = apart.layers["meniscus_clean"].toarray(), out.layers["meniscus_clean"][:150].toarray()
    assert abs(100.0 * (a.sum() - b.sum()) / X.sum()) <= 0.05
    if soup:
        assert abs(100.0 * (a[foreign].sum() - b[foreign].sum()) / X[foreign].sum()) <= 2.0
    else:
        np.testing.assert_array_equal(b, X)
    for name in ("meniscus_ambient_fraction", "meniscus_estimated_ambient_fraction", "meniscus_doublet_prob"):
        assert np.isfinite(out.obs[name]).all()
    assert np.isfinite(out.obsm["X_meniscus"]).all()


def test_shallow_cells_of_one_type_are_no_evidence_of_soup():
    """One type with a wide spread of depths: many shallow cells look empty, and nothing is taken from any."""
    rng = np.random.default_rng(187)
    p = rng.gamma(1.0, 1.0, 300)
    X = rng.poisson(rng.lognormal(np.log(1800.0), 0.7, 600)[:, None] * p / p.sum())
    out = _quiet(Meniscus(device="cpu").fit_transform, _adata(X))
    assert out.obs["meniscus_is_empty"].sum() >= 10 and out.uns["meniscus"]["K_star"] == 0
    assert (out.layers["meniscus_clean"] != sp.csr_matrix(X)).nnz == 0 and out.obs["meniscus_ambient_fraction"].max() == 0.0


# ------------------------------------------------------------------ whole counts
def test_rounded_counts_are_whole_reproducible_and_right_on_average():
    X, E, _, _ = _lane(np.random.default_rng(13), cells=240)
    fit = lambda seed=0, **k: Meniscus(device="cpu", seed=seed).fit_transform(_adata(X), empty_adata=_adata(E, prefix="e"), copy=True, **k).layers["meniscus_clean"]
    exact, whole, again = fit(), fit(round_counts=True), fit(round_counts=True)
    assert exact.dtype == np.float32 and np.abs(exact.data - np.rint(exact.data)).max() > 0.01
    assert np.issubdtype(whole.dtype, np.integer) and whole.data.min() > 0
    assert (whole != again).nnz == 0
    assert np.abs((whole - exact).toarray()).max() < 1.0
    assert abs(whole.sum() / exact.sum() - 1.0) < 0.005


# ------------------------------------------------------------------ threads
def test_samples_side_by_side_give_exactly_what_one_thread_gives():
    rng = np.random.default_rng(17)
    lanes = [_lane(rng, cells=60, empties=40, genes=80, soup=80.0) for _ in range(8)]
    cells = _adata(np.vstack([x[0] for x in lanes]), np.repeat([f"L{i}" for i in range(8)], 60))
    empties = _adata(np.vstack([x[1] for x in lanes]), np.repeat([f"L{i}" for i in range(8)], 40), "e")
    before = torch.get_num_threads()
    out = {}
    for n in (1, 8):
        m = Meniscus(device="cpu", n_threads=n)
        out[n] = _quiet(m.fit_transform, cells, sample_key="lane", empty_adata=empties, copy=True), m
        assert torch.get_num_threads() == before
    (one, m1), (many, m8) = out[1], out[8]
    # On 4-core runners (e.g. GitHub Actions), n=8 gives 4 workers x 2 OpenMP threads vs 1 thread,
    # introducing 1-ULP (~2e-8) float32 reduction rounding; enforce tight allclose parity across all outputs.
    np.testing.assert_allclose(one.obsm["X_meniscus"], many.obsm["X_meniscus"], rtol=1e-5, atol=1e-6)
    for name in ("meniscus_doublet_prob", "meniscus_doublet_score", "meniscus_ambient_fraction", "meniscus_estimated_ambient_fraction", "meniscus_occupancy"):
        np.testing.assert_allclose(one.obs[name].to_numpy(), many.obs[name].to_numpy(), rtol=1e-5, atol=1e-6, err_msg=name)
    assert np.array_equal(
        one.obs["meniscus_predicted_doublet"].to_numpy(),
        many.obs["meniscus_predicted_doublet"].to_numpy(),
    )
    a, b = one.layers["meniscus_clean"], many.layers["meniscus_clean"]
    assert a.shape == b.shape
    np.testing.assert_allclose(a.toarray(), b.toarray(), rtol=1e-5, atol=1e-6)
    assert a.sum() < cells.X.sum()
    np.testing.assert_allclose(m1.p_amb_.numpy(), m8.p_amb_.numpy(), rtol=1e-5, atol=1e-6)


def test_worker_crew_order_warnings_errors_and_deaths():
    import os
    from types import SimpleNamespace

    from meniscus._parallel import map_samples, sample_workers, thread_budget

    here = os.getpid()
    mat = SimpleNamespace(device=torch.device("cpu"), _is_csr=True)

    def work(s):
        if s == 3 and os.getpid() != here:
            os._exit(9)
        if s == 2:
            warnings.warn("told by sample 2", UserWarning)
        x = torch.ones(400_000, dtype=torch.float32)
        return s, os.getpid(), torch.get_num_threads(), float((x + x).sum())

    before = torch.get_num_threads()
    with thread_budget(4):
        assert sample_workers(2, mat) == 2 and sample_workers(1, mat) == 1
        assert sample_workers(8, SimpleNamespace(device=torch.device("cpu"), _is_csr=False)) == 1
        with pytest.warns(UserWarning) as told:
            found = list(map_samples(work, 8, mat))
        assert [f[0] for f in found] == list(range(8))
        assert found[3][1] == here and all(f[1] != here for i, f in enumerate(found) if i != 3)
        assert {f[2] for i, f in enumerate(found) if i != 3} == {1}
        assert {"told by sample 2"} < {str(w.message) for w in told}
        assert {f[2] for f in map_samples(lambda s: work(s), 2, mat)} == {max(1, torch.get_num_threads() // 2)}

        def fails(s):
            raise KeyError(f"sample {s}")

        with pytest.raises(KeyError, match="sample 0"):
            list(map_samples(fails, 3, mat))
    assert torch.get_num_threads() == before


# ------------------------------------------------------------------ command line and files
def _written(X, path):
    _adata(X).write_h5ad(path)
    return str(path)


def test_cli_threads_and_streamed_denoising(tmp_path, monkeypatch):
    X = np.zeros((4000, 1500), dtype=np.float32)
    X[:, ::25] = _lane(np.random.default_rng(19), cells=4000, genes=60, soup=0.0, depth=150.0)[0]
    source, out, sparse = _written(X, tmp_path / "in.h5ad"), tmp_path / "new" / "out.h5ad", tmp_path / "sparse.h5ad"
    fitted = []

    class Kept(Meniscus):
        def fit_transform(self, *args, **kwargs):
            fitted.append((self, super().fit_transform(*args, **kwargs)))
            return fitted[-1][-1]

    monkeypatch.setattr("meniscus.cli.Meniscus", Kept)
    before = torch.get_num_threads()
    assert cli_main([source, "-o", str(out), "--device", "cpu", "--threads", "2", "--no-clean", "--denoise"]) == 0
    assert torch.get_num_threads() == before
    model, result = fitted.pop()
    assert model.n_threads == 2
    with h5py.File(out) as f:
        layer = f["layers/meniscus_denoised"]
        assert layer.shape == X.shape and layer.compression == "gzip" and layer.chunks[0] < X.shape[0]
    backed = ad.read_h5ad(out, backed="r")
    assert np.abs(np.asarray(backed.layers["meniscus_denoised"]) - model.denoise(result)).max() < 1e-5
    backed.file.close()
    assert [p.name for p in out.parent.iterdir()] == ["out.h5ad"]

    small = _written(X[:200, ::25], tmp_path / "small.h5ad")
    assert cli_main([small, "-o", str(sparse), "--device", "cpu", "--no-clean", "--denoise-sparse"]) == 0
    model, result = fitted.pop()
    got = ad.read_h5ad(sparse)
    assert "meniscus_denoised" not in got.layers
    assert (got.obsp["meniscus_denoise_W"] != model.denoise(result, return_sparse_operator=True)[0]).nnz == 0


def test_backed_input_gives_the_same_result_and_file(tmp_path):
    X, E, _, _ = _lane(np.random.default_rng(23))
    source, empty = _written(X, tmp_path / "in.h5ad"), _written(E, tmp_path / "e.h5ad")
    memory = Meniscus(device="cpu").fit_transform(_adata(X), empty_adata=_adata(E))
    scaled = X / X.sum(1, keepdims=True) * 1e4
    for path, like in ((source, X), (_written(scaled.astype(np.float32), tmp_path / "scaled.h5ad"), None)):
        backed = ad.read_h5ad(path, backed="r")
        out = _quiet(Meniscus(device="cpu").fit_transform, backed, empty_adata=empty)
        np.testing.assert_array_equal(out["Z"], out.obsm["X_meniscus"])
        np.testing.assert_array_equal(out["doublet_prob"], out.obs["meniscus_doublet_prob"])
        assert out.layers["meniscus_clean"].shape == X.shape and list(out.obs_names) == list(memory.obs_names)
        assert "meniscus_doublet_prob" not in backed.obs
        if like is not None:
            assert np.abs((out.layers["meniscus_clean"] - memory.layers["meniscus_clean"])).max() < 1e-3
        backed.file.close()

    file = tmp_path / "out.h5ad"
    assert cli_main([source, "-o", str(file), "--device", "cpu", "--backed", "--empty", empty, "--round-counts", "--denoise"]) == 0
    got = ad.read_h5ad(file)
    assert (got.X != sp.csr_matrix(X)).nnz == 0
    assert np.issubdtype(got.layers["meniscus_clean"].dtype, np.integer) and got.layers["meniscus_denoised"].shape == X.shape
    assert "meniscus_ambient_fraction" in got.obs
    with pytest.raises(SystemExit, match="h5ad"):
        cli_main([str(tmp_path / "x.pbx"), "-o", str(file), "--backed"])


def _write_10x(X, barcodes, ids, names, types, folder, h5):
    folder.mkdir()
    with gzip.open(folder / "matrix.mtx.gz", "wb") as f:
        scipy.io.mmwrite(f, sp.coo_matrix(X.T.astype(np.int32)))
    with gzip.open(folder / "barcodes.tsv.gz", "wt") as f:
        f.writelines(f"{b}\n" for b in barcodes)
    with gzip.open(folder / "features.tsv.gz", "wt") as f:
        f.writelines("\t".join(row) + "\n" for row in zip(ids, names, types))
    M = sp.csr_matrix(X.astype(np.int32))
    text = lambda values: np.array(values, dtype="S")
    with h5py.File(h5, "w") as f:
        g = f.create_group("matrix")
        for name, value in dict(data=M.data, indices=M.indices.astype(np.int64), indptr=M.indptr.astype(np.int64), shape=np.array(X.T.shape, np.int32), barcodes=text(barcodes)).items():
            g[name] = value
        for name, value in dict(id=ids, name=names, feature_type=types).items():
            g[f"features/{name}"] = text(value)


def test_cell_ranger_folders_and_h5_files(tmp_path):
    X, E, _, _ = _lane(np.random.default_rng(29))
    genes = X.shape[1]
    ids = [f"ENSG{i:05d}" for i in range(genes)] + ["AB1"]
    names = ["TWIN", "TWIN"] + [f"g{i}" for i in range(2, genes)] + ["CD3_TotalSeq"]
    types = ["Gene Expression"] * genes + ["Antibody Capture"]
    raw = np.vstack([X, E])
    wide = lambda M: np.hstack([M, np.full((len(M), 1), 500, np.float32)])
    code = lambda n: [f"BC{i:06d}-1" for i in range(n)]
    _write_10x(wide(X), code(len(X)), ids, names, types, tmp_path / "filtered_feature_bc_matrix", tmp_path / "filtered.h5")
    _write_10x(wide(raw), code(len(raw)), ids, names, types, tmp_path / "raw_feature_bc_matrix", tmp_path / "raw.h5")
    got = {}
    for name, args in {
        "folder": [str(tmp_path / "filtered_feature_bc_matrix"), "--empty", str(tmp_path / "raw_feature_bc_matrix")],
        "h5": [str(tmp_path / "filtered.h5"), "--empty", str(tmp_path / "raw.h5")],
        "raw": [str(tmp_path / "raw.h5")],
    }.items():
        assert _quiet(cli_main, [*args, "-o", str(tmp_path / f"{name}.h5ad"), "--device", "cpu"]) == 0
        got[name] = ad.read_h5ad(tmp_path / f"{name}.h5ad")
    a = got["folder"]
    assert (a.X != sp.csr_matrix(X)).nnz == 0 and list(a.obs_names) == code(len(X))
    assert list(a.var_names[:3]) == ["TWIN", "TWIN-1", "g2"] and list(a.var["gene_id"]) == ids[:-1]
    assert (a.layers["meniscus_clean"] != got["h5"].layers["meniscus_clean"]).nnz == 0
    assert a.layers["meniscus_clean"].sum() < X.sum()
    assert got["raw"].n_obs == len(raw) and got["raw"].obs["meniscus_is_empty"][len(X):].mean() > 0.9
    with pytest.raises(SystemExit, match="Unsupported"):
        cli_main([str(tmp_path), "-o", str(tmp_path / "no.h5ad")])


def test_vernier_provenance_is_carried_on():
    X = _lane(np.random.default_rng(31), cells=80, genes=40)[0]
    sha = {}
    for key in ("vernier_provenance", "vernier"):
        a = _adata(X)
        a.uns[key] = {"schema_version": "1", "provenance_sha256": "ab" * 32}
        a.uns.setdefault("vernier", {"provenance_sha256": "cd" * 32})
        out = Meniscus(device="cpu").fit_transform(a, materialize_clean=False).uns["meniscus"]
        assert out["upstream_provenance_sha256"] == "ab" * 32
        sha[key] = out["meniscus_provenance_sha256"]
    assert sha["vernier_provenance"] == sha["vernier"]


def test_the_command_runs_as_a_program(tmp_path):
    X = _lane(np.random.default_rng(37), cells=80, genes=40)[0]
    source = _written(X, tmp_path / "in.h5ad")
    done = subprocess.run([sys.executable, "-m", "meniscus", source, "-o", str(tmp_path / "o.h5ad"), "--device", "cpu", "--threads", "2", "--round-counts"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert np.issubdtype(ad.read_h5ad(tmp_path / "o.h5ad").layers["meniscus_clean"].dtype, np.integer)


def test_cli_denoise_overwrites_existing_meniscus_denoised_layer(tmp_path):
    """Re-running ``meniscus --denoise`` on an .h5ad that already holds ``layers['meniscus_denoised']`` overwrites cleanly."""
    from meniscus.cli import main as cli_main

    rng = np.random.default_rng(78)
    X = sp.csr_matrix(rng.poisson(5.0, size=(60, 40)).astype(np.float32))
    a = ad.AnnData(X)
    a.layers["meniscus_denoised"] = np.full((60, 40), -999.0, dtype=np.float32)
    inp = tmp_path / "already_denoised.h5ad"
    out = tmp_path / "re_denoised.h5ad"
    a.write_h5ad(inp)

    rc = cli_main([str(inp), "-o", str(out), "--device", "cpu", "--no-clean", "--denoise"])
    assert rc == 0
    rt = ad.read_h5ad(out)
    assert "meniscus_denoised" in rt.layers
    dn = np.asarray(rt.layers["meniscus_denoised"])
    assert dn.shape == (60, 40) and np.isfinite(dn).all() and float(dn.min()) >= 0.0


def test_thread_budget_respects_omp_thread_limit_for_sparse_mm(monkeypatch):
    """``thread_budget`` never exceeds ``OMP_THREAD_LIMIT`` (both explicit and default ``None``) so ``torch.sparse.mm`` stays bit-exact."""
    import os
    import subprocess
    import sys

    from meniscus._parallel import thread_budget

    monkeypatch.setenv("OMP_THREAD_LIMIT", "2")
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        with thread_budget(None):
            assert torch.get_num_threads() == 2
        assert torch.get_num_threads() == 4
        with thread_budget(8):
            assert torch.get_num_threads() == 2
        assert torch.get_num_threads() == 4
    finally:
        torch.set_num_threads(before)

    # Real subprocess under OMP_THREAD_LIMIT=2: n_threads=8 must match n_threads=1 bit-for-bit on Meniscus.fit_transform!
    code = (
        "import numpy as np, scipy.sparse as sp; from meniscus import Meniscus; "
        "rng = np.random.default_rng(29); "
        "P = np.full((2, 60), 0.15); P[0, :20] = 6.0; P[1, 20:40] = 6.0; P /= P.sum(1, keepdims=True); "
        "X = sp.csr_matrix(np.vstack([rng.poisson(400 * P[0], (60, 60)), rng.poisson(400 * P[1], (60, 60))]).astype(np.float32)); "
        "a = Meniscus(device='cpu', seed=0, n_threads=1).fit_transform(X, materialize_clean=False); "
        "b = Meniscus(device='cpu', seed=0, n_threads=8).fit_transform(X, materialize_clean=False); "
        "assert np.array_equal(a['Z'], b['Z']), float(np.max(np.abs(a['Z'] - b['Z'])))"
    )
    env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", OMP_THREAD_LIMIT="2")
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
