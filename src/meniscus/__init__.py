"""Meniscus: Unified count-physics preprocessing for single-cell RNA-seq with zero tuning knobs."""
from ._pbx import PbxError, PbxReader, is_pbx_source, read_pbx
from .model import Meniscus

__version__ = "0.21.0"
__all__ = ["Meniscus", "PbxError", "PbxReader", "is_pbx_source", "read_pbx", "__version__"]
