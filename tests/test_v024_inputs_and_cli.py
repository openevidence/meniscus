"""Inputs that used to pass or fail in silence, the command line, and what a container lets a process use."""
import io
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from meniscus import Meniscus, __version__
from meniscus import _parallel
from meniscus.cli import main

ad = pytest.importorskip("anndata")
SRC = os.path.dirname(os.path.dirname(os.path.abspath(sys.modules["meniscus"].__file__)))


def _counts(cells=90, genes=60, seed=0):
    rng = np.random.default_rng(seed)
    rates = rng.gamma(0.7, 1.0, (3, genes))
    kind = np.arange(cells) % 3
    return rng.poisson(rng.lognormal(6, 0.4, cells)[:, None] * rates[kind] / rates[kind].sum(1, keepdims=True)).astype(np.float32)


def _data(cells=90):
    a = ad.AnnData(sp.csr_matrix(_counts(cells)))
    a.obs["batch"] = np.where(np.arange(cells) % 2, "a", "b")
    return a


def test_version_and_help_need_no_pytorch():
    code = "import sys, meniscus.cli as c, meniscus; c.build_parser().format_help(); assert meniscus.__version__ and not {'torch', 'numpy', 'scipy'} & set(sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": SRC}).returncode == 0


@pytest.mark.parametrize("out, more", [("-", []), ("x.h5ad.gz", []), (".", []), ("in.h5ad/x.h5ad", []), ("x.h5ad", ["--threads", "0"]), ("x.h5ad", ["--threads", "-5"]),
                                       ("x.h5ad", ["--denoise", "--denoise-sparse"]), ("x.h5ad", ["--batch-key", "none"]), ("x.h5ad", ["--empty", "none.h5ad"])])
def test_command_line_refuses_before_it_works(out, more, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    _data().write_h5ad("in.h5ad")
    with pytest.raises(SystemExit) as end:
        main(["in.h5ad", "-o", out, "--device", "cpu", *more])
    said = capsys.readouterr().err
    assert end.value.code == 2 and said.strip() and "Traceback" not in said and os.listdir() == ["in.h5ad"]


@pytest.mark.parametrize("name, content", [("no.h5ad", None), ("bad.h5ad", b"not a file of counts"), ("bad.pbx", b""), ("bad.h5", b"no")])
def test_command_line_tells_what_is_wrong_with_the_input(name, content, tmp_path, capsys):
    if content is not None:
        (tmp_path / name).write_bytes(content)
    with pytest.raises(SystemExit) as end:
        main([str(tmp_path / name), "-o", str(tmp_path / "out.h5ad"), "--device", "cpu"])
    assert end.value.code == 2 and capsys.readouterr().err.startswith("meniscus: ")


def test_denoising_after_the_embedding_alone():
    a = _data()
    model = Meniscus(device="cpu", seed=0)
    Z = model.fit_embed(a, batch_key="batch")
    assert "X_meniscus" not in a.obsm
    assert np.array_equal(model.denoise(a, batch_key="batch"), model.denoise(a, batch_key="batch", Z=Z))
    with pytest.raises(KeyError, match="X_meniscus"):                      # other cells are not taken for those of the fit
        model.denoise(a[::-1].copy(), batch_key="batch")
    with pytest.raises(TypeError, match="not both"):
        model.fit_embed(a, batch="batch", batch_key="batch")


@pytest.mark.parametrize("nothing", [None, np.nan])
def test_cells_without_a_label_are_no_batch(nothing):
    a = _data()
    a.obs["batch"] = a.obs["batch"].astype(object)
    a.obs.iloc[3, 0] = nothing
    for call in (lambda: Meniscus(device="cpu").fit_transform(a, batch_key="batch"), lambda: Meniscus(device="cpu").fit_embed(a, batch="batch"),
                 lambda: Meniscus(device="cpu").fit_transform(a.X, batch_idx=a.obs["batch"].to_numpy())):
        with pytest.raises(ValueError, match="no label"):
            call()


def test_matrices_that_are_none():
    with pytest.raises(ValueError, match="two dimensions"):
        Meniscus(device="cpu").fit_transform(np.array([1.0, 2.0, 3.0]))
    X = sp.coo_matrix(_counts())
    twice = sp.coo_matrix((np.r_[X.data, -5.0, 10.0], (np.r_[X.row, 0, 0], np.r_[X.col, 0, 0])), shape=X.shape)
    with pytest.raises(ValueError, match="negative"):
        Meniscus(device="cpu").fit_embed(twice)
    alone = np.zeros((100, 50), np.float32)
    alone[7] = np.random.default_rng(0).poisson(3, 50)
    assert Meniscus(device="cpu").fit_transform(sp.csr_matrix(alone))["K_star"] == 0


def test_counts_in_raw_are_found_in_memory_as_on_disk(tmp_path):
    a = _data()
    a.raw = a.copy()
    dense = a.X.toarray()
    a.X = (dense - dense.mean(0)) / (dense.std(0) + 1)
    a.write_h5ad(tmp_path / "scaled.h5ad")
    kept = a.X.copy()
    with pytest.warns(UserWarning, match="raw"):
        memory = Meniscus(device="cpu", seed=0).fit_transform(a)
    with pytest.warns(UserWarning, match="raw"):
        disk = Meniscus(device="cpu", seed=0).fit_transform(str(tmp_path / "scaled.h5ad"))
    assert np.array_equal(memory.obsm["X_meniscus"], disk.obsm["X_meniscus"]) and np.array_equal(memory.X.toarray(), dense)
    assert np.array_equal(a.X, kept) and "X_meniscus" not in a.obsm


def test_a_large_file_is_closed_after_the_embedding(tmp_path, monkeypatch):
    from meniscus import model
    monkeypatch.setattr(model, "_LARGE", 1)
    _data().write_h5ad(tmp_path / "large.h5ad")
    kept = Meniscus(device="cpu", seed=0)
    kept.fit_embed(str(tmp_path / "large.h5ad"), batch="batch")
    if os.path.isdir("/proc/self/fd"):
        import gc
        gc.collect()
        assert not [f for f in os.listdir("/proc/self/fd") if "large.h5ad" in (os.readlink(f"/proc/self/fd/{f}") if os.path.islink(f"/proc/self/fd/{f}") else "")]


def test_model_files_keep_their_name(tmp_path):
    model = Meniscus(device="cpu", seed=0)
    model.fit_embed(_data(), batch="batch")
    assert model.save(tmp_path / "my.model.v1").name == "my.model.v1.npz" and model.save(tmp_path / "other.npz").name == "other.npz"
    assert '"version": "' + __version__ in model.to_arrays()["meta_json"]
    again = Meniscus.load(tmp_path / "my.model.v1", device="cpu")
    assert torch.equal(again.Z_ref_, model.Z_ref_)
    (tmp_path / "other.npz").rename(tmp_path / "old.npz")                  # as versions before 0.24 named "old.v1"
    assert Meniscus.load(tmp_path / "old.v1", device="cpu").K_star_ == model.K_star_


def test_what_a_container_may_use_is_read_once_and_every_file_is_closed(monkeypatch):
    """The files were opened again for every block of cells, and left for the garbage collector to close."""
    import builtins
    opened, real = [], builtins.open

    def kept(path, *a, **k):
        if "cgroup" not in str(path):
            return real(path, *a, **k)
        text = "0::/pod\n" if str(path) == "/proc/self/cgroup" else "150000 100000\n" if str(path).endswith("/pod/cpu.max") else "max 100000\n"
        opened.append(io.StringIO(text))
        return opened[-1]

    _parallel._container_share.cache_clear()
    monkeypatch.setattr(builtins, "open", kept)
    try:
        shares = [_parallel._container_share() for _ in range(3)]
    finally:
        monkeypatch.undo()
        _parallel._container_share.cache_clear()
    assert shares == [1.5] * 3 and len(opened) == 3 and all(f.closed for f in opened)


def test_threads_stay_within_what_a_container_may_use(monkeypatch):
    before = torch.get_num_threads()
    monkeypatch.delenv("OMP_THREAD_LIMIT", raising=False)
    monkeypatch.setattr(_parallel, "_container_share", lambda: 1.5)
    for asked in (None, 64):
        with _parallel.thread_budget(asked):
            assert torch.get_num_threads() == 1
    monkeypatch.setattr(_parallel, "_container_share", lambda: None)
    with _parallel.thread_budget(None):
        assert torch.get_num_threads() == before
        torch.set_num_threads(before + 1)                                      # what is set inside does not stay
    assert torch.get_num_threads() == before


def test_the_estimated_share_covers_what_is_removed():
    """Two thirds of the foreign RNA were swapped between droplets, in proportion to their depth: the estimate left them out."""
    rng = np.random.default_rng(1)
    own = np.zeros((2, 400))
    own[0, :200], own[1, 200:] = rng.gamma(1.0, 1.0, 200), rng.gamma(1.0, 1.0, 200)
    own /= own.sum(1, keepdims=True)
    kind, depth = np.arange(1200) % 2, rng.lognormal(8, 0.6, 1200)
    foreign = own.mean(0)
    X = rng.poisson(depth[:, None] * (0.96 * own[kind] + 0.04 * foreign) + 60 * foreign)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = Meniscus(device="cpu", seed=0).fit_transform(sp.csr_matrix(X.astype(np.float32)), materialize_clean=False)
    removed, told = float(out["ambient_fraction"].mean()), float(out["estimated_ambient_fraction"].mean())
    assert removed > 0.015 and told > 0.9 * removed, (removed, told)
