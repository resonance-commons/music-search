"""Explicit local index construction and retrieval."""

import argparse
import sqlite3
import sys

from ._common import read_json, write_json
from .index import build_index, query
from .native import NativeIndex


def main():
    parser = argparse.ArgumentParser(description="Local, version-aware music vector search")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Build an index from recording JSON")
    build.add_argument("--input", required=True)
    build.add_argument("--database", required=True)
    build.add_argument("--replace", action="store_true")
    search = commands.add_parser("query", help="Find compatible nearest neighbors")
    search.add_argument("--database", required=True)
    vectors = search.add_mutually_exclusive_group(required=True)
    vectors.add_argument("--vector", help="One embedding JSON")
    vectors.add_argument("--vectors", help="Array of embeddings; share native index startup")
    search.add_argument("--backend", choices=("exact", "flat", "hnsw"), default="exact")
    search.add_argument("--ef-search", type=int, default=512)
    search.add_argument("--top-k", type=int, default=20)
    search.add_argument("--exclude-id", action="append", default=[])
    search.add_argument("--include-unknown-availability", action="store_true")
    search.add_argument("--output", "-o")
    search.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "build":
            result = build_index(read_json(args.input), args.database, replace=args.replace)
            write_json(result)
        else:
            embeddings = read_json(args.vectors) if args.vectors else [read_json(args.vector)]
            if not isinstance(embeddings, list) or not embeddings:
                raise ValueError("--vectors must contain a nonempty array of embeddings")
            options = {
                "top_k": args.top_k,
                "exclude_ids": args.exclude_id,
                "include_unknown_availability": args.include_unknown_availability,
            }
            if args.backend == "exact":
                results = [query(args.database, embedding, **options) for embedding in embeddings]
            else:
                with NativeIndex(args.database, backend=args.backend) as index:
                    results = [
                        index.query(embedding, **options, ef_search=args.ef_search)
                        for embedding in embeddings
                    ]
            result = {"schema_version": "1.0.0", "queries": results} if args.vectors else results[0]
            write_json(result, args.output, force=args.force)
    except (
        ValueError,
        OSError,
        sqlite3.Error,
        KeyError,
        TypeError,
        OverflowError,
        RuntimeError,
    ) as exc:
        print(f"music-search: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
