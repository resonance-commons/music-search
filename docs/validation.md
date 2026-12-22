# Local verification

## Initial implementation

Verified on 2026-12-18 using CPython 3.12.14, uv 0.12.15 and NumPy 2.5.5 in this repository's independent virtual environment.

- `uv sync --dev`: resolved and installed this component and its public dependencies; committed `uv.lock` uses public PyPI.
- `uv run --locked ruff check .`: passed.
- `uv run --locked ruff format --check .`: passed.
- `uv run --locked pytest -q`: **11 tests passed**.
- `uv build --wheel`: built `dist/music_search-0.1.0-py3-none-any.whl`.
- The built wheel's CLI `--help` was run from `/tmp` with `uv run --no-project --python 3.12 --with WHEEL music-search --help`; exit 0, with no sibling checkout required.

Evidence is synthetic behavioral and packaging verification. No real-world preference-quality, held-out listening, platform-wide support or GitHub Actions result is claimed here. Initial implementation and tests were AI-assisted; the local checks above were actually executed.

## Performance update 0.1.1

The complete local suite passes 17 tests, including a full-sort oracle across multiple batches, exact cutoff ties, Unicode IDs, filtering, top-k larger than the eligible catalogue and a corrupt late vector that must still be rejected with top-k=1. Ruff lint/format checks and the wheel build also pass. The [synthetic benchmark](performance.md) records before/after samples and query memory separately; it does not establish recommendation quality or multiuser service capacity. This update is AI-assisted.

The same 17 tests also pass against the built 0.1.1 wheel in an isolated environment with NumPy 1.26.4, covering the supported lower dependency series as well as the locked NumPy 2.5.5 environment.

## Native migration 0.2.0

On 2026-12-22 the local suite passes 42 tests with NumPy 2.5.5 / FAISS 1.16.1. The built standalone wheel also passes all 42 tests with NumPy 1.26.4 / FAISS 1.13.0; the older SWIG binding emits three dependency deprecation warnings. CI now runs both dependency series and sets native thread budgets explicitly. Ruff lint/format and wheel packaging are checked separately.

New behavioral coverage uses actual FAISS Flat/HNSW, filtered neighbor recall and float64 score arithmetic, opt-in unknown availability, heavy exclusions/exhaustion, global tie fallback, pinned snapshots across atomic replacement, concurrent reads/close, corrupt vectors/counts/availability/returned documents, incompatible namespaces and the native batch CLI. One explicitly mocked incomplete native response verifies exact fallback; other native retrieval checks run real kernels. Tests enforce filter policy rather than silently lowering result counts or relaxing constraints.

The [native benchmark](native-search.md) records independent-worker RSS and startup, latency, concurrent batches and recall against the float64 reference. Both favorable and unfavorable HNSW recall results are retained. This evidence is synthetic geometry and packaging validation, not personal relevance, million-item capacity or all-platform certification. Implementation and review were AI-assisted.
