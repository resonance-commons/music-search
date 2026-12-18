"""Version-aware audio-vector similarity search."""

from .index import build_index, query

__version__ = "0.1.1"
__all__ = ["build_index", "query"]
