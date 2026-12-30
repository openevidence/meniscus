"""Reader for Cell Ranger count matrices: matrix folders (``matrix.mtx``, ``barcodes.tsv``, ``features.tsv``) and ``.h5`` files."""
from __future__ import annotations

import gzip
import os
import pathlib
import warnings
from typing import Any

import numpy as np
import scipy.sparse as sp

from ._pbx import _dedup_names


def _member(folder: pathlib.Path, *names: str) -> pathlib.Path | None:
    for name in names:
        for path in (folder / f"{name}.gz", folder / name):
            if path.is_file():
                return path
    return None


def is_10x_source(obj: Any) -> bool:
    """Whether ``obj`` is the path of a folder with a ``matrix.mtx[.gz]`` or of an ``.h5`` file."""
    if not isinstance(obj, (str, os.PathLike)):
        return False
    path = pathlib.Path(os.fspath(obj))
    if path.is_dir():
        return _member(path, "matrix.mtx") is not None
    return path.suffix.lower() == ".h5"


def _table(path: pathlib.Path) -> list[list[str]]:
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as fh:
        return [line.rstrip("\r\n").split("\t") for line in fh if line.strip()]


def _read_folder(folder: pathlib.Path) -> tuple[sp.csr_matrix, dict[str, list[str]]]:
    from scipy.io import mmread

    barcodes, features = _member(folder, "barcodes.tsv"), _member(folder, "features.tsv", "genes.tsv")
    if barcodes is None or features is None:
        raise ValueError(f"10x matrix folder {str(folder)!r} needs barcodes.tsv[.gz] and features.tsv[.gz] (or genes.tsv) beside matrix.mtx.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # scipy's, on the class it returns: either kind will do here
        counts = sp.csr_matrix(mmread(str(_member(folder, "matrix.mtx"))).T)
    rows = _table(features)
    column = lambda i, other: [r[i] if len(r) > i else other(r) for r in rows]
    return counts, {
        "barcodes": [r[0] for r in _table(barcodes)],
        "gene_id": column(0, lambda r: ""),
        "gene_name": column(1, lambda r: r[0]),
        "feature_types": column(2, lambda r: "Gene Expression"),
    }


def _read_h5(path: pathlib.Path) -> tuple[sp.csr_matrix, dict[str, list[str]]]:
    try:
        import h5py
    except ImportError as exc:
        raise ImportError("Reading 10x '.h5' files needs 'h5py' (installed with 'meniscus-sc[anndata]').") from exc
    text = lambda values: [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values[()]]
    with h5py.File(path, "r") as f:
        if "matrix" in f:  # Cell Ranger 3 and later
            group = f["matrix"]
            features = group["features"]
            ids, names = text(features["id"]), text(features["name"])
            types = text(features["feature_type"]) if "feature_type" in features else ["Gene Expression"] * len(ids)
        else:  # before: one group per genome
            genomes = [k for k in f if isinstance(f[k], h5py.Group) and "gene_names" in f[k]]
            if len(genomes) != 1:
                raise ValueError(f"{str(path)!r} is not a 10x matrix of one genome (groups: {list(f)[:5]}).")
            group = f[genomes[0]]
            ids, names = text(group["genes"]), text(group["gene_names"])
            types = ["Gene Expression"] * len(ids)
        n_genes, n_cells = (int(x) for x in group["shape"][()])
        # compressed by barcode: as it stands, the CSR matrix of barcodes by genes
        counts = sp.csr_matrix((group["data"][()], group["indices"][()], group["indptr"][()]), shape=(n_cells, n_genes))
        return counts, {"barcodes": text(group["barcodes"]), "gene_id": ids, "gene_name": names, "feature_types": types}


def read_10x(source: str | os.PathLike[str]) -> Any:
    """Counts of a Cell Ranger folder or ``.h5`` file as AnnData (barcodes by genes), or as a CSR matrix where ``anndata`` is missing.

    ``var`` holds ``gene_id``, ``gene_name`` and ``feature_types``; ``var_names`` are the gene names, repeated ones told apart by a
    suffix. Of a matrix that also counts antibodies or guides, only the genes are kept.
    """
    path = pathlib.Path(os.fspath(source))
    counts, told = _read_folder(path) if path.is_dir() else _read_h5(path)
    barcodes = told.pop("barcodes")
    if counts.shape != (len(barcodes), len(told["gene_id"])):
        raise ValueError(f"10x matrix {str(path)!r}: {counts.shape[0]} x {counts.shape[1]} counts for {len(barcodes)} barcodes and {len(told['gene_id'])} features.")
    counts = counts.astype(np.float32)
    counts.sum_duplicates()
    genes = np.array([t == "Gene Expression" for t in told["feature_types"]], dtype=bool)
    if genes.any() and not genes.all():
        warnings.warn(f"{int((~genes).sum())} features that are not genes (antibodies, guides, ...) are left out.", UserWarning, stacklevel=3)
        counts = counts[:, np.flatnonzero(genes)].tocsr()
        told = {name: [v for v, g in zip(values, genes) if g] for name, values in told.items()}
    try:
        import anndata as ad
        import pandas as pd
    except ImportError:
        return counts
    return ad.AnnData(
        X=counts,
        obs=pd.DataFrame(index=pd.Index(barcodes, dtype=str)),
        var=pd.DataFrame(told, index=pd.Index(_dedup_names(told["gene_name"]), dtype=str)),
    )
