import json
import sqlite3
import subprocess
import sys

import numpy as np
import pytest

from music_search import build_index, query
from music_search._common import loads


def record(rid, values, *, available=True, space="toy:1"):
    return {
        "schema_version": "1.0.0",
        "recording_id": rid,
        "title": rid,
        "artists": ["Synthetic"],
        "available": available,
        "embedding": {"space_id": space, "dimensions": len(values), "values": values},
    }


def test_actual_cosine_ties_and_availability(tmp_path):
    db = tmp_path / "index.sqlite"
    records = [
        record("b", [2, 0]),
        record("a", [1, 0]),
        record("c", [0, 1]),
        record("d", [1, 0], available=False),
        record("e", [1, 0], available=None),
    ]
    build_index(records, db)
    needle = {"space_id": "toy:1", "dimensions": 2, "values": [7, 0]}
    result = query(db, needle, top_k=5)
    assert [r["recording_id"] for r in result["results"]] == ["a", "b", "c"]
    assert result["results"][0]["similarity"] == pytest.approx(1)
    assert result["results"][-1]["similarity"] == pytest.approx(0)
    result = query(db, needle, exclude_ids={"a", "b"}, include_unknown_availability=True)
    assert [r["recording_id"] for r in result["results"]] == ["e", "c"]


@pytest.mark.parametrize(
    "values", [[0, 0], [float("nan"), 1], [float("inf"), 1], [True, 1], ["1", 0]]
)
def test_invalid_vectors_do_not_publish(tmp_path, values):
    db = tmp_path / "index.sqlite"
    with pytest.raises(ValueError):
        build_index([record("a", values)], db)
    assert not db.exists()


def test_mixed_space_and_failed_replace_preserve_existing_snapshot(tmp_path):
    db = tmp_path / "index.sqlite"
    build_index([record("a", [1, 0])], db)
    previous = db.read_bytes()
    with pytest.raises(ValueError, match="incompatible"):
        build_index([record("a", [1, 0]), record("b", [1, 0], space="other")], db, replace=True)
    assert db.read_bytes() == previous
    with pytest.raises(FileExistsError):
        build_index([record("b", [0, 1])], db)
    with pytest.raises(ValueError, match="incompatible"):
        query(db, {"space_id": "other", "dimensions": 2, "values": [1, 0]})


def test_duplicate_identity_missing_embeddings_and_large_finite_vectors(tmp_path):
    db = tmp_path / "index.sqlite"
    a = record("a", [1e308, 1e308])
    result = build_index(
        [a, a.copy(), {"schema_version": "1.0.0", "recording_id": "missing", "embedding": None}], db
    )
    assert result["indexed_count"] == 1
    assert result["skipped_missing_embeddings"] == 1
    with pytest.raises(ValueError, match="Conflicting"):
        build_index([a, a | {"title": "Different"}], tmp_path / "bad.sqlite")


def test_damaged_blob_and_foreign_sqlite_fail(tmp_path):
    db = tmp_path / "index.sqlite"
    build_index([record("a", [1, 0])], db)
    with sqlite3.connect(db) as c:
        c.execute("update recordings set embedding=?", (b"bad",))
    with pytest.raises(ValueError, match="damaged"):
        query(db, {"space_id": "toy:1", "dimensions": 2, "values": [1, 0]})
    foreign = tmp_path / "foreign.sqlite"
    sqlite3.connect(foreign).close()
    with pytest.raises(ValueError, match="not a music-search"):
        query(foreign, {"space_id": "toy:1", "dimensions": 2, "values": [1, 0]})


def test_json_duplicate_keys_and_cli_output_protection(tmp_path):
    with pytest.raises(ValueError, match="Duplicate"):
        loads('{"recording_id":"a","recording_id":"b"}')
    source = tmp_path / "input.json"
    source.write_text(json.dumps([record("a", [1, 0])]))
    vector = tmp_path / "vector.json"
    vector.write_text(json.dumps({"space_id": "toy:1", "dimensions": 2, "values": [1, 0]}))
    db = tmp_path / "index.sqlite"
    command = [sys.executable, "-m", "music_search.cli"]
    build = subprocess.run(
        command + ["build", "--input", str(source), "--database", str(db)],
        capture_output=True,
        text=True,
    )
    assert build.returncode == 0, build.stderr
    output = tmp_path / "output.json"
    args = command + [
        "query",
        "--database",
        str(db),
        "--vector",
        str(vector),
        "--output",
        str(output),
    ]
    first = subprocess.run(args, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    assert json.loads(output.read_text())["results"][0]["recording_id"] == "a"
    previous = output.read_bytes()
    second = subprocess.run(args, capture_output=True, text=True)
    assert second.returncode == 2
    assert output.read_bytes() == previous


def test_schema_and_group_boundaries(tmp_path):
    db = tmp_path / "index.sqlite"
    with pytest.raises(ValueError, match="schema_version"):
        build_index([record("a", [1, 0]) | {"schema_version": "2.0.0"}], db)
    assert not db.exists()
    with pytest.raises(ValueError, match="recording_group_id"):
        build_index([record("a", [1, 0]) | {"recording_group_id": ["bad"]}], db)
    with pytest.raises(ValueError, match="schema_version"):
        build_index({"recordings": [record("a", [1, 0])]}, db)
    build_index([record("a", [1, 0]) | {"schema_version": "1.2.3", "future_field": 42}], db)


@pytest.mark.parametrize("top_k", [1, 20, 1024, 3000])
def test_multibatch_search_matches_full_sort_with_boundary_ties(tmp_path, top_k):
    rng = np.random.default_rng(123)
    # Many exact ties, negative similarities, exclusions and availability filters
    # cross the 1,024-row boundary. A full sort is an independent small oracle.
    documents = [
        record(
            f"synthetic:{i:05d}",
            [1, 0] if i % 3 else rng.normal(size=2).tolist(),
            available=None if i % 7 == 0 else i % 5 != 0,
        )
        for i in range(2200)
    ]
    documents.extend([record("é", [1, 0]), record("音乐", [1, 0])])
    db = tmp_path / "index.sqlite"
    build_index(list(reversed(documents)), db)
    excluded = {document["recording_id"] for document in documents[::11]}
    expected = []
    for document in documents:
        if document["available"] is False or document["recording_id"] in excluded:
            continue
        values = np.array(document["embedding"]["values"], dtype=np.float64)
        values /= np.max(np.abs(values))
        values /= np.linalg.norm(values)
        expected.append((float(np.clip(values[0], -1, 1)), document["recording_id"]))
    expected = sorted(expected, key=lambda item: (-item[0], item[1]))[:top_k]
    result = query(
        db,
        {"space_id": "toy:1", "dimensions": 2, "values": [1, 0]},
        top_k=top_k,
        exclude_ids=excluded,
        include_unknown_availability=True,
    )
    assert [item["recording_id"] for item in result["results"]] == [rid for _, rid in expected]
    assert [item["similarity"] for item in result["results"]] == pytest.approx(
        [score for score, _ in expected]
    )


def test_low_ranked_corrupt_vector_is_not_hidden_by_top_k(tmp_path):
    db = tmp_path / "index.sqlite"
    build_index([record(f"synthetic:{i:05d}", [1, 0]) for i in range(2200)], db)
    with sqlite3.connect(db) as connection:
        connection.execute(
            "UPDATE recordings SET embedding=? WHERE recording_id=?",
            (np.array([2.0, 0.0], dtype="<f8").tobytes(), "synthetic:02199"),
        )
    with pytest.raises(ValueError, match="nonnormalized"):
        query(db, {"space_id": "toy:1", "dimensions": 2, "values": [1, 0]}, top_k=1)


def test_no_eligible_results(tmp_path):
    db = tmp_path / "index.sqlite"
    build_index([record("unavailable", [1, 0], available=False)], db)
    assert query(db, {"space_id": "toy:1", "dimensions": 2, "values": [1, 0]})["results"] == []
