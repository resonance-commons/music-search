"""Version-aware audio-vector similarity search."""

from .index import build_index, query
from .native import NativeIndex

__version__ = "0.2.0"
__all__ = ["NativeIndex", "build_index", "query"]
