"""Command-line interface for Meniscus (.pbx, .h5ad and 10x Cell Ranger preprocessing)."""
from __future__ import annotations

import argparse
import os
import pathlib
import sys
from typing import Any, Iterator, Sequence

import numpy as np
import scipy.sparse as sp

from . import Meniscus, __version__
from .model import _coerce_input, _is_anndata, _is_h5ad_path

_NEEDS_ANNDATA = "The command line needs the optional dependency 'anndata' (pip install meniscus-sc[anndata])."
_SLAB_VALUES = 8_000_000  # denoised values held at once (64 MB in double precision)
_CHUNK_VALUES = 1 << 18  # per HDF5 chunk: 1 MB, which its cache holds


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="meniscus",
        description="Unified count-physics preprocessing for scRNA-seq (.pbx, .h5ad, and 10x Cell Ranger matrices).",
    )
    p.add_argument("input", help="Input .pbx file/URL, .h5ad file, 10x matrix folder, or 10x .h5 file; filtered or unfiltered.")
    p.add_argument("-o", "--out", required=True, help="Output .h5ad file path.")
    p.add_argument("--device", default="auto", help="Compute device: auto, cpu, or cuda (default: auto).")
    p.add_argument("--threads", type=int, default=None, help="CPU threads to use (default: all that torch would).")
    p.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    p.add_argument("--batch-key", default=None, help="obs column for integration batch.")
    p.add_argument("--sample-key", default=None, help="obs column for physical capture channel.")
    p.add_argument("--layer", default=None, help="Optional AnnData layer containing raw counts.")
    p.add_argument("--empty", default=None, help="Optional empty droplets, in any input format; split by sample if they have the --sample-key column.")
    p.add_argument("--backed", action="store_true", help="Leave the counts of an .h5ad input on disk instead of loading them.")
    p.add_argument("--no-clean", action="store_true", help="Skip materializing layers['meniscus_clean'].")
    p.add_argument("--round-counts", action="store_true", help="Store layers['meniscus_clean'] as whole numbers (unbiased random rounding).")
    p.add_argument("--denoise", action="store_true", help="Store LOMO denoised rates in layers['meniscus_denoised'] (cells x genes, written piece by piece).")
    p.add_argument("--denoise-sparse", action="store_true", help="Store the sparse cell-by-cell denoising operator W in obsp['meniscus_denoise_W'] instead of denoised rates; above 100,000 cells its factors, W = B @ C - diag(d), in obsp['meniscus_denoise_B'], obsp['meniscus_denoise_C'] and obs['meniscus_denoise_d'].")
    p.add_argument("--version", action="version", version=f"meniscus {__version__}")
    return p


def _load(source: str, backed: bool) -> Any:
    if backed and not _is_h5ad_path(source):
        raise SystemExit(f"--backed reads .h5ad files only, not {source!r}.")
    if _is_h5ad_path(source):
        try:
            import anndata as ad
        except ImportError as exc:
            raise SystemExit(_NEEDS_ANNDATA) from exc
        return ad.read_h5ad(source, backed="r") if backed else source          # the model reads it itself, as suits its size
    try:
        data, known = _coerce_input(source)
    except ImportError as exc:
        raise SystemExit(str(exc)) from exc
    if not known:
        raise SystemExit(f"Unsupported input format {source!r}; expected a .pbx file/URL, an .h5ad file, a 10x matrix folder, or a 10x .h5 file.")
    if not _is_anndata(data):
        raise SystemExit(_NEEDS_ANNDATA)
    return data


def _slab_rows(n_genes: int) -> tuple[int, int]:
    """Cells per HDF5 chunk, and cells denoised at once: a whole number of chunks."""
    chunk = max(1, _CHUNK_VALUES // max(n_genes, 1))
    return chunk, chunk * max(1, _SLAB_VALUES // (chunk * max(n_genes, 1)))


def _write_dense_layer(path: pathlib.Path, name: str, blocks: Iterator[tuple[int, int, np.ndarray]], shape: tuple[int, int]) -> None:
    """Add a dense layer to an .h5ad file, holding one block of cells at a time."""
    import h5py

    with h5py.File(path, "r+") as f:
        layers = f.require_group("layers")
        layers.attrs.setdefault("encoding-type", "dict")
        layers.attrs.setdefault("encoding-version", "0.1.0")
        if name in layers:
            del layers[name]
        chunk = min(_slab_rows(shape[1])[0], shape[0])
        out = layers.create_dataset(name, shape=shape, dtype=np.float32, chunks=(chunk, shape[1]), compression="gzip", compression_opts=1, shuffle=True)
        out.attrs["encoding-type"] = "array"
        out.attrs["encoding-version"] = "0.2.0"
        for start, end, block in blocks:
            out[start:end] = block


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    adata = _load(args.input, args.backed)
    model = Meniscus(device=args.device, seed=args.seed, n_threads=args.threads)
    keys = dict(batch_key=args.batch_key, sample_key=args.sample_key, layer=args.layer)
    res = model.fit_transform(adata, empty_adata=args.empty, materialize_clean=not args.no_clean, round_counts=args.round_counts, **keys)
    if args.layer == "raw" and "raw" not in res.layers:                        # the counts of .raw are X of the result
        keys["layer"] = None
    blocks = None
    if args.denoise_sparse:
        W = model.denoise(res, return_sparse_operator=True, **keys)[0]
        if sp.issparse(W):
            res.obsp["meniscus_denoise_W"] = W
        else:                                                                  # above 100,000 cells: W = B @ C - diag(d)
            res.obsp["meniscus_denoise_B"], res.obsp["meniscus_denoise_C"], res.obs["meniscus_denoise_d"] = W.B, W.C, W.d
    elif args.denoise:
        blocks = model.denoise_iter(res, axis="cells", chunk_rows=_slab_rows(res.n_vars)[1], **keys)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_name(f".{out_path.name}.{os.getpid()}.partial")  # an interrupted run leaves no file that looks finished
    try:
        if blocks is not None and hasattr(res, "layers") and "meniscus_denoised" in res.layers:
            del res.layers["meniscus_denoised"]
        res.write_h5ad(partial)
        if blocks is not None:
            _write_dense_layer(partial, "meniscus_denoised", blocks, (res.n_obs, res.n_vars))
        os.replace(partial, out_path)
    finally:
        partial.unlink(missing_ok=True)
        if args.backed:
            adata.file.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
