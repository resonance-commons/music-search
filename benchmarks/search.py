"""Reproducible synthetic exact-search benchmark; no private audio or library."""

import argparse
import hashlib
import json
import os
import platform
import sqlite3
import statistics
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np

from music_search import __version__, build_index, query
from music_search._common import write_json


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=positive, default=[10_000, 100_000])
    parser.add_argument("--dimensions", type=positive, default=12)
    parser.add_argument("--top-k", type=positive, default=20)
    parser.add_argument("--repeats", type=positive, default=7)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {
        "benchmark_schema_version": "1.0.0",
        "package_version": __version__,
        "synthetic": True,
        "seed": 20261218,
        "dimensions": args.dimensions,
        "top_k": args.top_k,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sqlite": sqlite3.sqlite_version,
            "platform": platform.system(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "thread_limits": {
                key: os.environ.get(key)
                for key in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS",
                )
            },
        },
        "measurement": "One warmup; sequential warm-cache queries, build excluded. "
        "Traced peak is a separate untimed query, excluding inputs and index construction; "
        "it is not total process RSS or a concurrent-load benchmark.",
        "cases": [],
    }
    for size in args.sizes:
        rng = np.random.default_rng(report["seed"])
        records = [
            {
                "schema_version": "1.0.0",
                "recording_id": f"synthetic:{i:09d}",
                "available": True,
                "embedding": {
                    "space_id": f"synthetic:benchmark:{args.dimensions}:v1",
                    "dimensions": args.dimensions,
                    "values": rng.normal(size=args.dimensions).tolist(),
                },
            }
            for i in range(size)
        ]
        needle = records[0]["embedding"] | {"values": rng.normal(size=args.dimensions).tolist()}
        with tempfile.TemporaryDirectory(prefix="music-search-benchmark-") as directory:
            database = Path(directory) / "index.sqlite"
            build_index(records, database)
            del records
            expected = query(database, needle, top_k=args.top_k)
            samples = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                result = query(database, needle, top_k=args.top_k)
                samples.append(time.perf_counter() - start)
                if result != expected:
                    raise RuntimeError("Nondeterministic query result")
            tracemalloc.start()
            query(database, needle, top_k=args.top_k)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        ids = [item["recording_id"] for item in expected["results"]]
        report["cases"].append(
            {
                "recordings": size,
                "samples_seconds": samples,
                "median_seconds": statistics.median(samples),
                "sample_p95_seconds": float(np.quantile(samples, 0.95)),
                "query_traced_peak_bytes": peak,
                "result_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            }
        )
    write_json(report, args.output)


if __name__ == "__main__":
    main()
