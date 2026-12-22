"""Synthetic native-search latency, startup, process memory and recall benchmark."""

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import faiss
import numpy as np

from music_search import NativeIndex, __version__, build_index, query
from music_search._common import write_json


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def worker(args):
    inputs = json.loads(args.queries_file.read_text())
    options = {"top_k": args.top_k, "exclude_ids": inputs["exclude_ids"]}
    started = time.perf_counter()
    index = None if args.worker == "exact" else NativeIndex(args.database, backend=args.worker)
    startup = time.perf_counter() - started

    def run(embedding):
        if index is None:
            return query(args.database, embedding, **options)
        return index.query(embedding, **options, ef_search=args.ef_search)

    def ids(result):
        return [item["recording_id"] for item in result["results"]]

    try:
        run(inputs["vectors"][0])  # One untimed warmup.
        samples = []
        expected = []
        fallbacks = []
        excluded = set(inputs["exclude_ids"])
        for repeat in range(args.repeats):
            for number, embedding in enumerate(inputs["vectors"]):
                started = time.perf_counter()
                result = run(embedding)
                samples.append(time.perf_counter() - started)
                if any(
                    item["recording_id"] in excluded or item["recording"]["available"] is not True
                    for item in result["results"]
                ):
                    raise RuntimeError("Retrieval violated filtering policy")
                if repeat == 0:
                    expected.append(ids(result))
                    fallbacks.append(result.get("retrieval", {}).get("exact_fallback"))
                elif ids(result) != expected[number]:
                    raise RuntimeError("Repeated query changed its results")
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            concurrent = list(executor.map(run, inputs["vectors"]))
        batch_seconds = time.perf_counter() - started
        if [ids(result) for result in concurrent] != expected:
            raise RuntimeError("Concurrent queries changed their results")
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {
            "backend": args.worker,
            "startup_seconds": startup,
            "samples_seconds": samples,
            "median_seconds": statistics.median(samples),
            "sample_p95_seconds": float(np.quantile(samples, 0.95)),
            "process_peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
            "concurrent_queries": len(inputs["vectors"]),
            "concurrent_batch_seconds": batch_seconds,
            "concurrent_queries_per_second": len(inputs["vectors"]) / batch_seconds,
            "result_ids": expected,
            "fallbacks": fallbacks,
        }
    finally:
        if index is not None:
            index.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=positive, default=[10_000, 100_000])
    parser.add_argument("--dimensions", type=positive, default=12)
    parser.add_argument("--queries", type=positive, default=40)
    parser.add_argument("--repeats", type=positive, default=3)
    parser.add_argument("--top-k", type=positive, default=20)
    parser.add_argument("--ef-search", type=positive, default=512)
    parser.add_argument("--concurrency", type=positive, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", choices=("exact", "flat", "hnsw"), help=argparse.SUPPRESS)
    parser.add_argument("--database", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--queries-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        write_json(worker(args))
        return
    report = {
        "benchmark_schema_version": "1.0.0",
        "synthetic": True,
        "seed": 20261222,
        "package_version": __version__,
        "dimensions": args.dimensions,
        "top_k": args.top_k,
        "queries": args.queries,
        "repeats": args.repeats,
        "concurrency": args.concurrency,
        "ef_search": args.ef_search,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "faiss": faiss.__version__,
            "platform": platform.system(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "native_threads_per_worker": 1,
        },
        "measurement": "Independent subprocess per backend; one warmup, timed validation/search/"
        "document fetch, startup separate. RSS is each whole worker's peak including imports and "
        "native structures, not an incremental allocation estimate. Concurrent throughput is an "
        "in-process microbenchmark, not a network-service capacity or human relevance result.",
        "cases": [],
    }
    env = os.environ | {
        key: "1"
        for key in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        )
    }
    for size in args.sizes:
        rng = np.random.default_rng(report["seed"])
        records = [
            {
                "schema_version": "1.0.0",
                "recording_id": f"synthetic:{i:09d}",
                "available": None if i % 7 == 0 else i % 11 != 0,
                "embedding": {
                    "space_id": f"synthetic:native-benchmark:{args.dimensions}:v1",
                    "dimensions": args.dimensions,
                    "values": rng.normal(size=args.dimensions).tolist(),
                },
            }
            for i in range(size)
        ]
        inputs = {
            "exclude_ids": [item["recording_id"] for item in records[::17]],
            "vectors": [
                records[0]["embedding"] | {"values": rng.normal(size=args.dimensions).tolist()}
                for _ in range(args.queries)
            ],
        }
        backends = []
        with tempfile.TemporaryDirectory(prefix="native-search-benchmark-") as directory:
            database = Path(directory) / "index.sqlite"
            queries = Path(directory) / "queries.json"
            queries.write_text(json.dumps(inputs, allow_nan=False))
            build_index(records, database)
            del records
            for backend in ("exact", "flat", "hnsw"):
                process = subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--worker",
                        backend,
                        "--database",
                        str(database),
                        "--queries-file",
                        str(queries),
                        "--top-k",
                        str(args.top_k),
                        "--ef-search",
                        str(args.ef_search),
                        "--repeats",
                        str(args.repeats),
                        "--concurrency",
                        str(args.concurrency),
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                backends.append(json.loads(process.stdout))
        reference = backends[0]["result_ids"]
        for backend in backends:
            recall = [
                len(set(expected) & set(actual)) / len(expected) if expected else 1.0
                for expected, actual in zip(reference, backend["result_ids"], strict=True)
            ]
            backend["recall_at_k_per_query"] = recall
            backend["mean_recall_at_k"] = statistics.mean(recall)
            backend["minimum_recall_at_k"] = min(recall)
            del backend["result_ids"]
        report["cases"].append({"recordings": size, "backends": backends})
    write_json(report, args.output)


if __name__ == "__main__":
    main()
