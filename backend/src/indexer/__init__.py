"""Lazy package exports for indexer modules."""
from __future__ import annotations

from typing import Any

__all__ = [
    "VectorQuantizer",
    "IVFPQIndex",
    "AdaptiveIndexSelector",
    "GeometricPruner",
    "ConcurrentSearcher",
    "RangeGETLoader",
    "LazyIndexLoader",
    "PersistentFTSIndex",
]


def __getattr__(name: str) -> Any:
    if name in ("VectorQuantizer", "IVFPQIndex", "AdaptiveIndexSelector", "GeometricPruner"):
        from src.indexer import compression

        return getattr(compression, name)
    if name in ("ConcurrentSearcher", "RangeGETLoader", "LazyIndexLoader"):
        from src.indexer import parallel_search

        return getattr(parallel_search, name)
    if name == "PersistentFTSIndex":
        from src.indexer.fts import PersistentFTSIndex

        return PersistentFTSIndex
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
