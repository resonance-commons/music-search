# Music Search

Local exact cosine search for [Resonance Commons](https://github.com/resonance-commons), independently versioned as `music-search` 0.1.1. It consumes recording JSON, publishes a private SQLite snapshot and returns compatible neighboring recordings. It does not infer user preferences or acquire music.

```sh
uv sync --locked --dev
uv run --locked music-search build --input examples/recordings.json --database /tmp/music-index.sqlite
uv run --locked music-search query --database /tmp/music-index.sqlite \
  --vector examples/vector.json --exclude-id rec:synthetic-a --top-k 3
```

Python 3.12+ and NumPy are required; no sibling repository, account, audio or model download is needed. The example identities and vectors are synthetic and establish no retrieval-quality benchmark.

```python
from music_search import build_index, query

build_index(recordings, "private/index.sqlite")
neighbors = query("private/index.sqlite", embedding, top_k=20, exclude_ids={"rec:seed"})
```

`recordings` is an array or a `{"recordings": [...]}` envelope. The [versioned contracts](docs/contracts.md) define recording and embedding shapes. A build accepts exactly one `space_id` and dimension; it counts and skips records whose embedding is null, and rejects invalid, zero, nonfinite or incompatible vectors. Identical duplicate IDs collapse; conflicting duplicates fail. Namespace semantics must include weights, preprocessing and aggregation, not merely dimension. The caller owns that truthful namespace declaration.

Normalization is explicit L2 in float64. Search uses bounded 1,024-row numerical batches and a streaming top-k heap instead of collecting and sorting every score. Query working memory is O(1024 × dimensions + top_k), excluding SQLite buffers, exclusions and returned documents; all eligible vectors are still scanned and validated. Stable `recording_id` ordering resolves ties. Returned `similarity` is cosine, not a probability. Results contain the original recording document, while normalized vectors are stored separately. Only `available: true` is returned by default; `--include-unknown-availability` / `include_unknown_availability=True` explicitly includes null availability. False remains excluded. `--exclude-id` can be repeated.

Index publication is atomic and refuses an existing path unless `--replace` / `replace=True` is explicit. SQLite snapshots have a component application ID and schema version, and queries open them read-only. Keep indexes private and rebuild them for a new embedding space. They are immutable snapshots, not a concurrent-write database. Query `--output FILE` writes finite JSON atomically, refuses existing files and symlinks, and supports explicit `--force` for ordinary files. Errors exit 2 on stderr; stdout contains JSON.

Run `uv run --locked ruff check .`, `uv run --locked ruff format --check .`, `uv run --locked pytest -q`, and `uv build --wheel`. Tests cover ranking/filtering, namespaces, unsafe values, atomic output protection, duplicate identity and the actual CLI. See [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md).

Code is **AGPL-3.0-or-later**; synthetic examples are CC0-1.0. No model weights or personal data are distributed. Initial implementation is AI-assisted; synthetic checks prove behavior, not real-world recommendation accuracy.

Input envelopes/records require an explicit compatible `schema_version` (major 1); additive minor versions and unknown optional fields are tolerated. Malformed or future-major data is rejected before use.

See [initial verification evidence](docs/validation.md) for the exact local checks and their limits.

Version 0.1.1 preserves the exact-search policy, public API and SQLite format. Existing indexes remain usable. See [performance measurements and reproduction](docs/performance.md) for the before/after synthetic benchmark and the remaining linear-scan limit.
