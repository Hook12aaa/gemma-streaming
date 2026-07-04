"""Run Gemma 3 4B under a memory budget on Apple Silicon by streaming layers from SSD (MLX).

The user-facing surface is re-exported lazily: importing this package must not pull
in ``mlx`` (CI and ``gemma-streaming --help`` depend on an mlx-free import), so the
heavy submodules are only imported on first attribute access via PEP 562.
"""
from importlib import import_module

__version__ = "0.1.0"

_LAZY: dict[str, tuple[str, str]] = {
    "StreamedModel": ("gemma_streaming.core.residency", "StreamedModel"),
    "run_generate": ("gemma_streaming.inference.generate", "run_generate"),
    "run_bench": ("gemma_streaming.inference.bench", "run_bench"),
    "ChatSession": ("gemma_streaming.inference.chat", "ChatSession"),
    "repl": ("gemma_streaming.inference.chat", "repl"),
    "apply_reglu": ("gemma_streaming.surgery", "apply_reglu"),
    "resolve_surgery": ("gemma_streaming.surgery", "resolve_surgery"),
    "phys_footprint": ("gemma_streaming.system.footprint", "phys_footprint"),
}

__all__ = ["__version__", *_LAZY]


def __getattr__(name: str) -> object:
    try:
        module_name, attr = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    return getattr(import_module(module_name), attr)


def __dir__() -> list[str]:
    return sorted(__all__)
