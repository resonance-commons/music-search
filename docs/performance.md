# Exact search performance

Version 0.1.1 replaces catalogue-wide score storage and sorting with the standard library's streaming `heapq.nsmallest`. Numerical work still runs in bounded 1,024-row NumPy batches. All eligible rows are consumed and validated, including rows outside the eventual top-k. Filters, stable ID tie order, cosine scores, returned documents and the index schema remain unchanged. No index rebuild or new dependency is required.

For N eligible recordings, dimension D, batch size B=1024 and k requested neighbors, numerical work remains O(ND). Score selection changes from O(N log N) time/O(N) storage to O(N log k) time/O(k) storage (k=1 is linear). Query working arrays occupy O(BD+k), in addition to exclusions, SQLite buffers and returned documents. Asking for the entire catalogue still requires storing the requested results. Index construction still validates an in-memory input collection; this change does not make the build a streaming importer.

## Measured evidence

Captured locally on 2026-12-18: CPython 3.12.14, NumPy 2.5.5, SQLite 3.53.1, Darwin arm64, 18 reported CPUs, native thread limits set to one. Baseline source: `52a1c87` (0.1.0). The same synthetic generator, query, script and environment were used before and after. There is one warmup and seven sequential warm-cache calls per case. Input generation and index construction are excluded. The memory column is `tracemalloc` peak during a separate untimed query, not total process RSS.

| Synthetic catalogue, 12 dimensions, k=20 | Median before | Median after | Traced peak before | Traced peak after |
| --- | ---: | ---: | ---: | ---: |
| 10,000 recordings | 10.27 ms | 8.12 ms | 2.62 MiB | 0.75 MiB |
| 100,000 recordings | 109.40 ms | 74.34 ms | 24.20 MiB | 0.75 MiB |

Selected ID hashes agree before/after in both cases. Raw samples, environment, sample p95 and checksums are in [before.json](benchmarks/before.json) and [after.json](benchmarks/after.json). Seven samples do not establish a reliable production tail-latency guarantee. This is a single-process microbenchmark with synthetic vectors, not a relevance, concurrent-load or large-service capacity evaluation.

## Reproduce

From this standalone repository:

```sh
uv sync --locked --dev
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --locked python benchmarks/search.py --output /tmp/music-search-benchmark.json
```

The output path must not already exist. Use `--sizes`, `--dimensions`, `--top-k` and `--repeats` to vary the workload. To compare with 0.1.0, run this same script against a separate checkout/environment at `52a1c87`; the script only calls the unchanged public API.

Exact retrieval is intentionally retained as a correctness baseline. If measured latency or throughput at the intended catalogue/concurrency becomes insufficient, evaluate a native approximate index against this baseline, including recall@k and filter semantics. An approximate backend changes retrieval behavior and should have its own explicit policy and benchmark. A new language or remote vector service is not required by the measurements above.
