import json
import sqlite3
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError

import numpy as np
import pytest

from music_search import NativeIndex, build_index, query


def collection(count=600, dimensions=12):
    rng = np.random.default_rng(20261222)
    return [
        {
            "schema_version": "1.0.0",
            "recording_id": f"synthetic:{i:06d}",
            "available": None if i % 7 == 0 else i % 11 != 0,
            "embedding": {
                "space_id": "synthetic:native:v1",
                "dimensions": dimensions,
                "values": rng.normal(size=dimensions).tolist(),
            },
        }
        for i in range(count)
    ]


@pytest.mark.parametrize("backend", ["flat", "hnsw"])
@pytest.mark.parametrize("include_unknown", [False, True])
def test_real_native_filtered_recall_and_scores(tmp_path, backend, include_unknown):
    records = collection()
    db = tmp_path / "index.sqlite"
    build_index(records, db)
    excluded = {item["recording_id"] for item in records[::5]}
    by_id = {item["recording_id"]: item for item in records}
    with NativeIndex(db, backend=backend) as index:
        for source in records[20:25]:
            options = {"exclude_ids": excluded, "include_unknown_availability": include_unknown}
            actual = index.query(source["embedding"], **options)
            expected = query(db, source["embedding"], **options)
            assert actual["retrieval"]["exact_fallback"] is None
            assert actual["retrieval"]["backend"] == f"faiss_{backend}"
            actual_ids = [item["recording_id"] for item in actual["results"]]
            reference = {item["recording_id"] for item in expected["results"]}
            assert len(actual_ids) == 20
            assert len(reference & set(actual_ids)) / len(reference) >= 0.95
            assert actual == index.query(source["embedding"], **options)
            assert not set(actual_ids) & excluded
            needle = np.array(source["embedding"]["values"])
            needle /= np.linalg.norm(needle)
            for item in actual["results"]:
                document = by_id[item["recording_id"]]
                assert document["available"] is True or (
                    include_unknown and document["available"] is None
                )
                values = np.array(document["embedding"]["values"])
                values /= np.linalg.norm(values)
                assert item["similarity"] == pytest.approx(
                    np.clip(values @ needle, -1, 1), abs=1e-12
                )


@pytest.mark.parametrize("backend", ["flat", "hnsw"])
def test_global_tie_falls_back_to_exact_id_order(tmp_path, backend):
    records = collection(400, 2)
    for item in records:
        item["embedding"]["values"] = [1, 0]
    db = tmp_path / "index.sqlite"
    build_index(list(reversed(records)), db)
    with NativeIndex(db, backend=backend) as index:
        actual = index.query(records[0]["embedding"], top_k=7)
    assert actual.pop("retrieval")["exact_fallback"] == "tied_cutoff"
    assert actual == query(db, records[0]["embedding"], top_k=7)


def test_heavy_exclusions_exhaustion_and_empty_pool(tmp_path):
    records = collection(300)
    db = tmp_path / "index.sqlite"
    build_index(records, db)
    excluded = {item["recording_id"] for item in records[:-3]}
    with NativeIndex(db) as index:
        actual = index.query(records[0]["embedding"], exclude_ids=excluded, top_k=20)
        assert actual.pop("retrieval")["exact_fallback"] == "small_eligible_pool"
        assert actual == query(db, records[0]["embedding"], exclude_ids=excluded, top_k=20)
        empty = index.query(
            records[0]["embedding"], exclude_ids=[item["recording_id"] for item in records]
        )
        assert empty["results"] == []


def test_incomplete_native_candidates_use_exact_fallback(tmp_path, monkeypatch):
    records = collection()
    db = tmp_path / "index.sqlite"
    build_index(records, db)
    with NativeIndex(db) as index:
        monkeypatch.setattr(
            index._index,
            "search",
            lambda *args, **kwargs: (np.zeros((1, 1)), np.array([[-1]])),
        )
        actual = index.query(records[0]["embedding"])
    assert actual.pop("retrieval")["exact_fallback"] == "insufficient_candidates"
    assert actual == query(db, records[0]["embedding"])


@pytest.mark.parametrize("damage", ["count", "dimensions", "blob", "nonfinite", "availability"])
def test_corrupt_snapshot_rejected_before_native_use(tmp_path, damage):
    records = collection(120)
    db = tmp_path / "index.sqlite"
    build_index(records, db)
    with sqlite3.connect(db) as connection:
        if damage in {"count", "dimensions"}:
            metadata = json.loads(connection.execute("SELECT value FROM metadata").fetchone()[0])
            metadata["indexed_count" if damage == "count" else "dimensions"] = (
                500 if damage == "count" else 2**31
            )
            connection.execute("UPDATE metadata SET value=?", (json.dumps(metadata),))
        elif damage == "availability":
            connection.execute(
                "UPDATE recordings SET available=2 WHERE recording_id=?",
                (records[-1]["recording_id"],),
            )
        else:
            blob = b"bad" if damage == "blob" else np.full(12, np.nan, dtype="<f8").tobytes()
            connection.execute(
                "UPDATE recordings SET embedding=? WHERE recording_id=?",
                (blob, records[-1]["recording_id"]),
            )
    with pytest.raises(ValueError):
        NativeIndex(db)


def test_snapshot_is_pinned_across_atomic_replacement(tmp_path):
    records = collection(150)
    db = tmp_path / "index.sqlite"
    build_index(records, db)
    with NativeIndex(db) as index:
        before = index.query(records[0]["embedding"])
        replacement = [
            item | {"recording_id": "replacement:" + item["recording_id"]} for item in records
        ]
        build_index(replacement, db, replace=True)
        assert index.query(records[0]["embedding"]) == before
        assert query(db, records[0]["embedding"])["results"][0]["recording_id"].startswith(
            "replacement:"
        )


def test_concurrent_reads_and_close_wait_for_active_query(tmp_path, monkeypatch):
    records = collection(150)
    db = tmp_path / "index.sqlite"
    build_index(records, db)
    index = NativeIndex(db, backend="flat")
    embeddings = [item["embedding"] for item in records[10:22]]
    expected = [index.query(embedding) for embedding in embeddings]
    with ThreadPoolExecutor(max_workers=4) as executor:
        assert list(executor.map(index.query, embeddings)) == expected
        original = index._query
        entered = threading.Event()
        release = threading.Event()

        def held(*args):
            entered.set()
            if not release.wait(5):
                raise RuntimeError("Test query did not get released")
            return original(*args)

        monkeypatch.setattr(index, "_query", held)
        pending = executor.submit(index.query, embeddings[0])
        assert entered.wait(5)
        closing = executor.submit(index.close)
        try:
            with pytest.raises(TimeoutError):
                closing.result(timeout=0.05)
        finally:
            release.set()
        assert pending.result(timeout=5) == expected[0]
        closing.result(timeout=5)
    index.close()
    with pytest.raises(ValueError, match="closed"):
        index.query(embeddings[0])


@pytest.mark.parametrize(
    "options",
    [{"top_k": True}, {"ef_search": False}, {"ef_search": 0}, {"include_unknown_availability": 1}],
)
def test_native_argument_validation(tmp_path, options):
    records = collection(2)
    db = tmp_path / "index.sqlite"
    build_index(records, db)
    with NativeIndex(db) as index:
        with pytest.raises(ValueError):
            index.query(records[0]["embedding"], **options)
        with pytest.raises(ValueError, match="incompatible"):
            index.query(records[0]["embedding"] | {"space_id": "wrong"})


def test_cli_native_batch_uses_versioned_envelopes(tmp_path):
    records = collection(150)
    db = tmp_path / "index.sqlite"
    build_index(records, db)
    vectors = tmp_path / "vectors.json"
    vectors.write_text(json.dumps([item["embedding"] for item in records[:2]]))
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "music_search.cli",
            "query",
            "--database",
            str(db),
            "--vectors",
            str(vectors),
            "--backend",
            "hnsw",
            "--top-k",
            "5",
        ],
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    assert result["schema_version"] == "1.0.0"
    assert len(result["queries"]) == 2
    assert all(len(item["results"]) == 5 for item in result["queries"])
    assert all(item["retrieval"]["backend"] == "faiss_hnsw" for item in result["queries"])


@pytest.mark.parametrize("damage", ["identity", "availability", "space", "vector"])
def test_selected_document_cannot_disagree_with_native_index(tmp_path, damage):
    records = collection(150)
    db = tmp_path / "index.sqlite"
    build_index(records, db)
    document = json.loads(json.dumps(records[1]))
    if damage == "identity":
        document["recording_id"] = "wrong"
    elif damage == "availability":
        document["available"] = False
    elif damage == "space":
        document["embedding"]["space_id"] = "wrong"
    else:
        document["embedding"]["values"][0] += 1
    with sqlite3.connect(db) as connection:
        connection.execute(
            "UPDATE recordings SET document=? WHERE recording_id=?",
            (json.dumps(document), records[1]["recording_id"]),
        )
    with NativeIndex(db) as index:
        with pytest.raises(ValueError):
            index.query(records[1]["embedding"], top_k=1)
    with pytest.raises(ValueError):
        query(db, records[1]["embedding"], top_k=1)


def test_no_available_native_recordings(tmp_path):
    records = [item | {"available": False} for item in collection(100)]
    db = tmp_path / "index.sqlite"
    build_index(records, db)
    with NativeIndex(db) as index:
        assert index.query(records[0]["embedding"])["results"] == []
