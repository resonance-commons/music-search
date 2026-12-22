# Native CPU search, version 0.2.0

`NativeIndex` moves neighbor search into FAISS's C++ CPU implementation. Python owns the validated API, recording identity, availability/exclusion policy and result contract. FAISS is an MIT-licensed dependency installed by the package manager, not copied source or redistributed model weights. GitHub's language statistics describe this repository's Python facade, not the implementation languages of its dependencies.

## Choosing a backend

- `query(database, embedding, ...)` remains the original streaming float64 exact reference. Its API, output shape and SQLite format remain compatible.
- `NativeIndex(database, backend="flat")` is the native API default. FAISS exhaustively searches float32 vectors, then Python/NumPy rescores up to `max(4 × top_k, 64)` eligible candidates in float64. This is the preferred starting point for the current 12-dimensional DSP representation.
- `NativeIndex(database, backend="hnsw")` builds a native HNSW graph with 32 neighbors and construction effort 128. It avoids an exhaustive query scan, with a recall/latency tradeoff controlled by `ef_search` (default 512). Actual effort is at least the candidate count. This backend must be evaluated for the intended embedding distribution, catalogue size, filters and top-k.

Float32 shortlisting can differ from the global float64 reference even with Flat. Every native result therefore declares `retrieval.approximate: true` unless an exact fallback ran. Float64 rescoring improves the returned similarities; it does not recover an omitted neighbor. Stable IDs resolve ties within the rescored candidate set, without promising global exact ordering. Scores remain cosine similarities, not preference probabilities.

Availability and exclusions are passed as native ID selectors, then enforced again at the Python boundary. False availability is always excluded; unknown availability needs explicit opt-in. If the eligible pool is at most `max(top_k, 64)`, too few candidates are found, or a cutoff tie within 1e-12 is detected, the pinned SQLite reference supplies an exact result. Fallbacks remain explicit, rather than silently relaxing filters or returning an unnecessarily short list.

## Persistent lifecycle and concurrency

Construct the native index once at worker startup and reuse it across requests:

```python
from music_search import NativeIndex

with NativeIndex("private/index.sqlite", backend="flat") as index:
    result = index.query(embedding, top_k=20, exclude_ids={"rec:seed"})
    # This same index can serve further or concurrent read-only queries.
```

Queries use per-call search parameters and selectors; they do not mutate global FAISS thread settings or the graph. CPU search can run concurrently; SQLite document fetches are serialized on the pinned connection. `close()` rejects new queries, waits for in-flight work, closes the snapshot and releases native/vector storage. Use the context manager or close explicitly.

The operator owns native thread budgets. For several request workers, setting `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` before process startup avoids accidental oversubscription. The library does not change the user's process-wide settings. Benchmark the actual worker/concurrency configuration rather than extrapolating one query's latency.

The native index validates and loads every stored vector at startup. It pins a SQLite read snapshot, so atomic replacement does not mix old vectors with new recording documents. Stored row counts, dimensions, finite unit vectors, IDs and availability are checked before native use. Corrupt vectors/availability outside the requested top-k are rejected during startup; document bodies are validated when returned and must agree with their stored identity, availability, namespace and vector.

Native structures are reconstructed from checked numeric arrays. No `faiss.read_index` or `deserialize_index` is used on caller-supplied bytes. This intentionally trades graph startup cost for avoiding an additional unsafe binary input format and keeping existing SQLite artifacts usable. The catalogue must remain immutable while a reader is open, except for atomic publication of a new snapshot.

## CLI and migration

Existing `build` and exact `query` commands continue to work. Use `--backend flat` or `--backend hnsw` to select native retrieval. A single `--vector FILE` keeps the standard result envelope. `--vectors FILE` accepts a nonempty array of embedding objects and returns `{"schema_version":"1.0.0","queries":[RESULT,...]}`, sharing startup across the batch. All queries in the batch must succeed before the output is published. Existing atomic output/no-overwrite rules remain in force.

Native envelopes add:

| Field under `retrieval` | Meaning |
| --- | --- |
| `backend`, `faiss_version` | Requested native implementation and installed library version |
| `approximate` | Whether the result came from a shortlist rather than exact fallback; includes Flat quantization |
| `graph_approximate` | Whether HNSW graph search supplied the final shortlist |
| `search_precision`, `score_precision` | Candidate search and final cosine precision |
| `candidate_count` | Eligible native candidates before final truncation, or zero if native search was bypassed |
| `ef_search` | Effective HNSW effort, otherwise null |
| `exact_fallback` | `small_eligible_pool`, `insufficient_candidates`, `tied_cutoff`, or null |

The result remains a compatible 1.x search envelope consumed by downstream components. Existing indexes require no rebuild, namespace change or audio reanalysis. The new mandatory native dependency and API are released as package version 0.2.0. Keep native objects resident: constructing an HNSW graph separately for every CLI request can be slower than the exact reference.

## Actual synthetic measurements

Measured on 2026-12-22, CPython 3.12.14, NumPy 2.5.5, FAISS 1.16.1, Darwin arm64, 18 reported CPUs. Each backend runs in an independent subprocess with native thread budgets set to one. Each case uses seeded normal random vectors, fixed availability/exclusions and 40 held-out query vectors. These are geometric retrieval tests, not human taste or recommendation-quality validation. One warmup precedes 120 timed queries per backend for the 12-D top-20 cases. Timings include query validation and fetching/validating returned documents. Native startup measures constructor/load/build time separately, excluding process launch and imports; total cold CLI latency is higher.

| 100,000 recordings, 12-D, top-20 | Exact reference | Native Flat | Native HNSW, effort 512 |
| --- | ---: | ---: | ---: |
| Median query | 58.81 ms | 2.24 ms | 2.15 ms |
| Sample p95 | 62.59 ms | 2.47 ms | 2.58 ms |
| Native startup | n/a | 0.077 s | 5.946 s |
| Whole-worker peak RSS | 66.8 MiB | 100.9 MiB | 128.8 MiB |
| Mean/minimum recall@20 | 100% / 100% | 100% / 100% | 100% / 100% |

Flat is the recommended native default here: HNSW saves very little query time while requiring substantially more startup and memory. For 100,000 12-D recordings and top-200 (the candidate-pool workload), medians are 63.17 ms exact, 7.68 ms Flat and 7.57 ms HNSW. Both native backends recover all reference neighbors on the 20 tested queries; HNSW's effective effort is 800 because of oversampling.

Quality is workload-dependent. At 10,000 recordings in 128 dimensions, HNSW effort 128 recovers **94.875% mean / 80% minimum** recall@20 on 40 queries. Effort 512 raises this to **99.875% mean / 95% minimum**, while Native Flat recovers 100% on this test. Increasing effort improves measured recall but is not a universal accuracy guarantee. HNSW is not automatically suitable just because an embedding has more dimensions.

Raw samples, per-query recalls, fallbacks, concurrent-batch throughput, startup and RSS are committed in:

- [12-D, top-20](benchmarks/native-12d.json)
- [12-D, top-200](benchmarks/native-12d-k200.json)
- [128-D, effort 128](benchmarks/native-128d-ef128.json)
- [128-D, effort 512](benchmarks/native-128d-ef512.json)

RSS includes the whole worker and native allocations, unlike the historical exact benchmark's `tracemalloc` metric. They must not be directly compared. Concurrent throughput is a four-thread in-process batch measurement, including Python/SQLite work; it is not an authenticated network-service capacity or production p95 guarantee. Startup/import costs, memory residency and approximate recall are material parts of the migration.

## Reproduce

```sh
uv sync --locked --dev
uv run --locked python benchmarks/native_search.py --output /tmp/native-12d.json
uv run --locked python benchmarks/native_search.py --sizes 10000 --dimensions 128 \
  --queries 40 --repeats 2 --ef-search 128 --output /tmp/native-128d-ef128.json
uv run --locked python benchmarks/native_search.py --sizes 10000 --dimensions 128 \
  --queries 40 --repeats 2 --output /tmp/native-128d-ef512.json
uv run --locked python benchmarks/native_search.py --sizes 100000 --top-k 200 \
  --queries 20 --repeats 2 --output /tmp/native-12d-k200.json
```

Output paths must not exist. The script sets thread budgets only in its benchmark subprocesses. Process RSS measurement uses Unix `resource`; the runtime API does not depend on it. Input/index construction remains an in-memory batch operation, and this migration does not add a remote database, HTTP service, automatic profile refresh or inference model.
