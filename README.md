# Music Search

Local vector search for [Resonance Commons](https://github.com/resonance-commons), independently versioned as `music-search` 0.2.0. Resident CPU search now uses FAISS's **C++** engine, with a Python API and the original float64 exact search retained as a reference. It consumes recording JSON, publishes a private SQLite snapshot and returns compatible neighboring recordings. It does not infer user preferences or acquire music.

```sh
uv sync --locked --dev
uv run --locked music-search build --input examples/recordings.json --database /tmp/music-index.sqlite
uv run --locked music-search query --database /tmp/music-index.sqlite \
  --vector examples/vector.json --exclude-id rec:synthetic-a --top-k 3
```

Python 3.12+, NumPy and `faiss-cpu` are required; no sibling repository, account, audio or model download is needed. FAISS is an MIT-licensed external native dependency, so GitHub still classifies the repository's own source as Python. The example identities and vectors are synthetic and establish no human recommendation-quality benchmark.

```python
from music_search import build_index, query

build_index(recordings, "private/index.sqlite")
neighbors = query("private/index.sqlite", embedding, top_k=20, exclude_ids={"rec:seed"})
```

For repeated queries, construct a native index once and reuse it:

```python
from music_search import NativeIndex

with NativeIndex("private/index.sqlite", backend="flat") as index:
    neighbors = index.query(embedding, top_k=20, exclude_ids={"rec:seed"})
    other_neighbors = index.query(other_embedding, top_k=20)
```

`flat` exhaustively searches float32 vectors in C++; `hnsw` traverses an approximate native graph. Both rescore a larger shortlist in float64, apply native availability/exclusion filters, and return explicit `retrieval` provenance. The native shortlist does **not** guarantee the global float64 ordering. Small eligible pools, insufficient candidates and detected cutoff ties fall back to the exact reference. See [native API, migration and quality measurements](docs/native-search.md) before choosing a backend.

The CLI keeps exact search as its compatible default. Select native search explicitly, and share startup across a batch when appropriate:

```sh
uv run --locked music-search query --database private/index.sqlite \
  --vectors queries.json --backend flat --top-k 20
uv run --locked music-search query --database private/index.sqlite \
  --vector query.json --backend hnsw --ef-search 512
```

`queries.json` is a nonempty array of embedding objects; batch output is `{"schema_version":"1.0.0","queries":[RESULT,...]}`. A single `--vector` returns the usual result envelope. Repeated online requests should use the resident Python API; separate CLI invocations rebuild the native structures.

`recordings` is an array or a `{"recordings": [...]}` envelope. The [versioned contracts](docs/contracts.md) define recording and embedding shapes. A build accepts exactly one `space_id` and dimension; it counts and skips records whose embedding is null, and rejects invalid, zero, nonfinite or incompatible vectors. Identical duplicate IDs collapse; conflicting duplicates fail. Namespace semantics must include weights, preprocessing and aggregation, not merely dimension. The caller owns that truthful namespace declaration.

Normalization is explicit L2 in float64. The reference `query()` uses bounded 1,024-row numerical batches and a streaming top-k heap instead of collecting and sorting every score. Reference query working memory is O(1024 × dimensions + top_k), excluding SQLite buffers, exclusions and returned documents; all eligible vectors are scanned and validated. Stable `recording_id` ordering resolves ties. Returned `similarity` is cosine, not a probability. Native indexes instead validate/load the snapshot once and retain vectors/optional graph in memory. Results contain the original recording document, while normalized vectors are stored separately. Only `available: true` is returned by default; `--include-unknown-availability` / `include_unknown_availability=True` explicitly includes null availability. False remains excluded. `--exclude-id` can be repeated.

Index publication is atomic and refuses an existing path unless `--replace` / `replace=True` is explicit. SQLite snapshots have a component application ID and schema version, and queries open them read-only. Keep indexes private and rebuild them for a new embedding space. They are immutable snapshots, not a concurrent-write database. Query `--output FILE` writes finite JSON atomically, refuses existing files and symlinks, and supports explicit `--force` for ordinary files. Errors exit 2 on stderr; stdout contains JSON.

Run `uv run --locked ruff check .`, `uv run --locked ruff format --check .`, `uv run --locked pytest -q`, and `uv build --wheel`. Tests cover ranking/filtering, namespaces, unsafe values, atomic output protection, duplicate identity and the actual CLI. See [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md).

Code is **AGPL-3.0-or-later**; synthetic examples are CC0-1.0. No model weights or personal data are distributed. Initial implementation is AI-assisted; synthetic checks prove behavior, not real-world recommendation accuracy.

Input envelopes/records require an explicit compatible `schema_version` (major 1); additive minor versions and unknown optional fields are tolerated. Malformed or future-major data is rejected before use.

See [initial verification evidence](docs/validation.md) for the exact local checks and their limits.

Version 0.2.0 adds the native API and mandatory FAISS dependency without changing the existing SQLite format or exact-query policy. Existing indexes remain usable; no audio reanalysis or rebuild is required. Native results add retrieval provenance within the compatible 1.x envelope. See [native migration](docs/native-search.md) and the [historical 0.1.1 exact-search optimization](docs/performance.md).
