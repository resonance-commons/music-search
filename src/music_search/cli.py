"""Explicit local index construction and retrieval."""

import argparse
import sqlite3
import sys

from ._common import read_json, write_json
from .index import build_index, query


def main():
    parser = argparse.ArgumentParser(description="Local, version-aware exact music vector search")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Build an index from recording JSON")
    build.add_argument("--input", required=True)
    build.add_argument("--database", required=True)
    build.add_argument("--replace", action="store_true")
    search = commands.add_parser("query", help="Find compatible nearest neighbors")
    search.add_argument("--database", required=True)
    search.add_argument("--vector", required=True)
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
            result = query(
                args.database,
                read_json(args.vector),
                top_k=args.top_k,
                exclude_ids=args.exclude_id,
                include_unknown_availability=args.include_unknown_availability,
            )
            write_json(result, args.output, force=args.force)
    except (ValueError, OSError, sqlite3.Error, KeyError, TypeError, OverflowError) as exc:
        print(f"music-search: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
