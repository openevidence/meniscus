"""Command-line interface for Meniscus (.pbx and .h5ad preprocessing)."""
from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Sequence

from . import Meniscus, __version__
from ._pbx import is_pbx_source, read_pbx


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="meniscus",
        description="Unified count-physics preprocessing for scRNA-seq (.pbx and .h5ad).",
    )
    p.add_argument("input", help="Input .pbx file/URL or .h5ad file.")
    p.add_argument("-o", "--out", required=True, help="Output .h5ad file path.")
    p.add_argument("--device", default="auto", help="Compute device: auto, cpu, or cuda (default: auto).")
    p.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    p.add_argument("--batch-key", default=None, help="obs column for integration batch.")
    p.add_argument("--sample-key", default=None, help="obs column for physical capture channel.")
    p.add_argument("--layer", default=None, help="Optional AnnData layer containing raw counts.")
    p.add_argument("--empty", default=None, help="Optional empty-droplet .pbx or .h5ad path/URL.")
    p.add_argument("--no-clean", action="store_true", help="Skip materializing layers['meniscus_clean'].")
    p.add_argument("--denoise", action="store_true", help="Store LOMO denoised rates in layers['meniscus_denoised'].")
    p.add_argument("--version", action="version", version=f"meniscus {__version__}")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if is_pbx_source(args.input):
        adata = read_pbx(args.input, as_anndata=True)
    elif str(args.input).lower().endswith(".h5ad"):
        try:
            import anndata as ad
        except ImportError as exc:
            raise SystemExit("Reading .h5ad requires optional dependency 'anndata' (pip install meniscus-sc[anndata]).") from exc
        adata = ad.read_h5ad(args.input)
    else:
        raise SystemExit(f"Unsupported input format {args.input!r}; expected a .pbx file/URL or .h5ad file.")

    model = Meniscus(device=args.device, seed=args.seed)
    res = model.fit_transform(
        adata,
        batch_key=args.batch_key,
        sample_key=args.sample_key,
        layer=args.layer,
        empty_adata=args.empty,
        materialize_clean=not args.no_clean,
    )
    if args.denoise:
        res.layers["meniscus_denoised"] = model.denoise(
            res,
            batch_key=args.batch_key,
            sample_key=args.sample_key,
            layer=args.layer,
        )
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res.write_h5ad(out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
