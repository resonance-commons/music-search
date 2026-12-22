"""Resident FAISS search over validated SQLite snapshots, without binary deserialization."""

import threading
from contextlib import contextmanager

import faiss
import numpy as np

from ._common import identifier
from .index import _arguments, _compatible, _envelope, _exact, _metadata, _open, _results


class NativeIndex:
    """Keep a native CPU index resident for repeated, concurrent read-only queries.

    `hnsw` traverses an approximate graph; `flat` exhaustively searches float32
    vectors. Both rescore a shortlist in float64. `query()` remains the separate
    exact float64 reference. Closing waits for in-flight queries.
    """

    def __init__(self, database, *, backend="flat"):
        if not isinstance(backend, str) or backend not in {"hnsw", "flat"}:
            raise ValueError("Native backend must be hnsw or flat")
        self._condition = threading.Condition()
        self._sql_lock = threading.Lock()
        self._active = 0
        self._closed = False
        self._connection = _open(database, shared=True)
        self._backend = backend
        try:
            # Pin the SQLite read snapshot, including after atomic file replacement.
            self._connection.execute("BEGIN")
            self._metadata = _metadata(self._connection)
            dimensions = self._metadata["dimensions"]
            count = self._metadata["indexed_count"]
            if self._connection.execute("SELECT count(*) FROM recordings").fetchone()[0] != count:
                raise ValueError("Index recording count does not match metadata")
            self._vectors = np.empty((count, dimensions), dtype=np.float64)
            self._ids = []
            availability = []
            cursor = self._connection.execute(
                "SELECT recording_id,available,embedding FROM recordings ORDER BY recording_id"
            )
            offset = 0
            while rows := cursor.fetchmany(1024):
                if offset + len(rows) > count:
                    raise ValueError("Index recording count does not match metadata")
                for rid, available, blob in rows:
                    identifier(rid)
                    if available not in (None, 0, 1):
                        raise ValueError("Invalid index availability")
                    if not isinstance(blob, bytes) or len(blob) != dimensions * 8:
                        raise ValueError("Index contains a damaged embedding")
                    self._vectors[offset] = np.frombuffer(blob, dtype="<f8")
                    self._ids.append(rid)
                    availability.append(available)
                    offset += 1
                block = self._vectors[offset - len(rows) : offset]
                if not np.isfinite(block).all() or not np.allclose(
                    np.linalg.norm(block, axis=1), 1, atol=1e-8
                ):
                    raise ValueError("Index contains nonfinite or nonnormalized embeddings")
            if offset != count or len(set(self._ids)) != count:
                raise ValueError("Index recording count/identities do not match metadata")
            self._labels = {rid: label for label, rid in enumerate(self._ids)}
            self._confirmed = np.array([value == 1 for value in availability])
            self._possible = np.array([value != 0 for value in availability])
            self._selectors = {
                False: faiss.IDSelectorBatch(np.flatnonzero(self._confirmed).astype(np.int64)),
                True: faiss.IDSelectorBatch(np.flatnonzero(self._possible).astype(np.int64)),
            }
            self._counts = {False: int(self._confirmed.sum()), True: int(self._possible.sum())}
            if backend == "hnsw":
                self._index = faiss.IndexHNSWFlat(dimensions, 32, faiss.METRIC_INNER_PRODUCT)
                self._index.hnsw.efConstruction = 128
            else:
                self._index = faiss.IndexFlatIP(dimensions)
            # Construct native structures only from checked numeric arrays. Never
            # call faiss.read_index/deserialize_index on caller-provided bytes.
            self._index.add(self._vectors.astype(np.float32))
        except BaseException:
            self.close()
            raise

    @contextmanager
    def _lease(self):
        with self._condition:
            if self._closed:
                raise ValueError("Native index is closed")
            self._active += 1
        try:
            yield
        finally:
            with self._condition:
                self._active -= 1
                self._condition.notify_all()

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.wait_for(lambda: self._active == 0)
            if self._connection is not None:
                self._connection.close()
                self._connection = None
            self._index = None
            self._vectors = None
            self._ids = []
            self._labels = {}
            self._selectors = {}
            self._confirmed = self._possible = None

    def __enter__(self):
        if self._closed:
            raise ValueError("Native index is closed")
        return self

    def __exit__(self, *_):
        self.close()

    def query(
        self,
        embedding,
        *,
        top_k=20,
        exclude_ids=(),
        include_unknown_availability=False,
        ef_search=512,
    ):
        """Return filtered, float64-rescored neighbors with explicit retrieval provenance."""
        space, dimensions, needle, excluded = _arguments(
            embedding, top_k, exclude_ids, include_unknown_availability
        )
        if type(ef_search) is not int or not 1 <= ef_search <= 1_000_000:
            raise ValueError("ef_search must be an integer between 1 and 1000000")
        with self._lease():
            _compatible(self._metadata, space, dimensions)
            return self._query(needle, top_k, excluded, include_unknown_availability, ef_search)

    def _query(self, needle, top_k, excluded, include_unknown, ef_search):
        mask = self._possible if include_unknown else self._confirmed
        blocked = np.array(
            [self._labels[rid] for rid in excluded if rid in self._labels], dtype=np.int64
        )
        eligible_count = self._counts[include_unknown] - int(mask[blocked].sum())
        fallback = None
        candidate_count = 0
        if eligible_count <= max(top_k, 64):
            fallback = "small_eligible_pool"
        else:
            selector = self._selectors[include_unknown]
            if len(blocked):
                excluded_selector = faiss.IDSelectorBatch(blocked)
                not_excluded = faiss.IDSelectorNot(excluded_selector)
                selector = faiss.IDSelectorAnd(selector, not_excluded)
            candidates = min(eligible_count, max(top_k * 4, 64))
            if self._backend == "hnsw":
                params = faiss.SearchParametersHNSW()
                params.efSearch = max(ef_search, candidates)
            else:
                params = faiss.SearchParameters()
            params.sel = selector
            _, labels = self._index.search(
                needle.astype(np.float32)[None, :], candidates, params=params
            )
            labels = np.unique(labels[0][labels[0] >= 0])
            if np.any(labels >= len(self._ids)):
                raise ValueError("Native index returned invalid labels")
            # Enforce policy again at the boundary, independently of native filtering.
            labels = labels[mask[labels] & ~np.isin(labels, blocked)]
            candidate_count = len(labels)
            if candidate_count < min(top_k, eligible_count):
                fallback = "insufficient_candidates"
            else:
                scores = np.clip(self._vectors[labels] @ needle, -1, 1)
                best = sorted(
                    (
                        (float(score), self._ids[label])
                        for score, label in zip(scores, labels, strict=True)
                    ),
                    key=lambda item: (-item[0], item[1]),
                )
                if len(best) > top_k and abs(best[top_k - 1][0] - best[top_k][0]) <= 1e-12:
                    fallback = "tied_cutoff"
        with self._sql_lock:
            if fallback:
                result = _exact(
                    self._connection, self._metadata, needle, top_k, excluded, include_unknown
                )
            else:
                result = _envelope(
                    self._metadata,
                    _results(self._connection, best[:top_k], self._metadata),
                    include_unknown,
                )
        result["retrieval"] = {
            "backend": f"faiss_{self._backend}",
            "faiss_version": faiss.__version__,
            "approximate": fallback is None,
            "graph_approximate": self._backend == "hnsw" and fallback is None,
            "search_precision": "float64" if fallback else "float32",
            "score_precision": "float64",
            "candidate_count": candidate_count,
            "ef_search": max(ef_search, min(eligible_count, max(top_k * 4, 64)))
            if self._backend == "hnsw" and fallback is None
            else None,
            "exact_fallback": fallback,
        }
        return result
