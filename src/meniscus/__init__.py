"""Meniscus: Unified count-physics preprocessing for single-cell RNA-seq with zero tuning knobs."""
import importlib as _importlib
import os as _os

_os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

__version__ = "0.24.1"
__all__ = ["Meniscus", "embed", "PbxError", "PbxReader", "is_pbx_source", "read_pbx", "__version__"]
_WHERE = {"Meniscus": "model", "embed": "model", "PbxError": "_pbx", "PbxReader": "_pbx", "is_pbx_source": "_pbx", "read_pbx": "_pbx"}


def __getattr__(name: str):
    """PyTorch takes seconds to load: it is loaded when the first of these names is used, not to tell the version."""
    if name in _WHERE:
        value = getattr(_importlib.import_module(f"{__name__}.{_WHERE[name]}"), name)
        globals()[name] = value
        return value
    try:
        return _importlib.import_module(f"{__name__}.{name}") if not name.startswith("__") else _missing(name)
    except ModuleNotFoundError as exc:
        if exc.name != f"{__name__}.{name}":
            raise
        _missing(name)


def _missing(name: str):
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
