import json
import sqlite3
import subprocess
import sys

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
