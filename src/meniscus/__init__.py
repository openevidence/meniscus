"""Meniscus: Unified count-physics preprocessing for single-cell RNA-seq with zero tuning knobs."""
import os as _os
_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from ._pbx import PbxError, PbxReader, is_pbx_source, read_pbx
from .model import Meniscus, embed

__version__ = "0.23.0"
__all__ = ["Meniscus", "embed", "PbxError", "PbxReader", "is_pbx_source", "read_pbx", "__version__"]
