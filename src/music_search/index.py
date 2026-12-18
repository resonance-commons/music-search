"""Persistent exact cosine retrieval with one explicit embedding namespace."""

import heapq
import json
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np

from ._common import identifier, loads, recordings, vector

APPLICATION_ID = 0x52434D53


def _scores(cursor, needle, dimensions, excluded):
    """Scan and validate all eligible vectors without retaining catalogue scores."""
    while chunk := cursor.fetchmany(1024):
        eligible = [(rid, blob) for rid, blob in chunk if rid not in excluded]
        if not eligible:
            continue
        values = []
        for _, blob in eligible:
            if len(blob) != dimensions * 8:
                raise ValueError("Index contains a damaged embedding")
            values.append(np.frombuffer(blob, dtype="<f8"))
        matrix = np.stack(values)
        norms = np.linalg.norm(matrix, axis=1)
        if not np.isfinite(matrix).all() or not np.allclose(norms, 1, atol=1e-8):
            raise ValueError("Index contains nonfinite or nonnormalized embeddings")
        similarity = np.clip(matrix @ needle, -1, 1)
        for (rid, _), score in zip(eligible, similarity, strict=True):
            yield float(score), rid


def build_index(records, database, *, replace=False):
    """Atomically build a private SQLite index; missing embeddings are counted and skipped."""
    documents = recordings(records)
    destination = Path(database)
    if destination.is_symlink():
        raise ValueError("Refusing a symbolic-link index")
    if destination.exists() and not replace:
        raise FileExistsError("Index already exists; use replace=True or --replace explicitly")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".music-search-", dir=destination.parent)
    os.close(fd)
    namespace = None
    skipped = 0
    count = 0
    try:
        with closing(sqlite3.connect(temporary)) as connection:
            connection.execute(f"pragma application_id={APPLICATION_ID}")
            connection.executescript(
                "CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);"
                "CREATE TABLE recordings(recording_id TEXT PRIMARY KEY,available INTEGER,"
                "embedding BLOB NOT NULL,document TEXT NOT NULL);"
            )
            for document in documents:
                if document.get("embedding") is None:
                    skipped += 1
                    continue
                space, dimensions, values = vector(document["embedding"])
                if namespace is None:
                    namespace = (space, dimensions)
                if namespace != (space, dimensions):
                    raise ValueError("Index contains incompatible embedding spaces or dimensions")
                connection.execute(
                    "INSERT INTO recordings VALUES(?,?,?,?)",
                    (
                        document["recording_id"],
                        document.get("available"),
                        values.astype("<f8").tobytes(),
                        json.dumps(document, ensure_ascii=False, allow_nan=False),
                    ),
                )
                count += 1
            if namespace is None:
                raise ValueError("No usable embeddings were supplied")
            metadata = {
                "schema_version": "1.0.0",
                "space_id": namespace[0],
                "dimensions": namespace[1],
                "indexed_count": count,
                "skipped_missing_embeddings": skipped,
                "normalization": "L2; float64 little endian",
                "retrieval": "exact cosine, not calibrated probability",
            }
            connection.execute("INSERT INTO metadata VALUES('index',?)", (json.dumps(metadata),))
            connection.commit()
        if replace:
            os.replace(temporary, destination)
        else:
            os.link(temporary, destination)
        return metadata
    finally:
        Path(temporary).unlink(missing_ok=True)


def query(
    database,
    embedding,
    *,
    top_k=20,
    exclude_ids=(),
    include_unknown_availability=False,
):
    """Return deterministic nearest neighbors; unknown availability is excluded by default."""
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if type(include_unknown_availability) is not bool:
        raise ValueError("include_unknown_availability must be boolean")
    excluded = {identifier(rid) for rid in exclude_ids}
    space, dimensions, needle = vector(embedding)
    path = Path(database).resolve(strict=True)
    uri = path.as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        if connection.execute("pragma application_id").fetchone()[0] != APPLICATION_ID:
            raise ValueError("This is not a music-search index")
        row = connection.execute("SELECT value FROM metadata WHERE key='index'").fetchone()
        if not row:
            raise ValueError("Index metadata is missing")
        metadata = loads(row[0])
        if metadata.get("schema_version") != "1.0.0":
            raise ValueError("Unsupported index schema version")
        if (space, dimensions) != (metadata["space_id"], metadata["dimensions"]):
            raise ValueError("Query and index use incompatible embedding spaces or dimensions")
        condition = (
            "available=1 OR available IS NULL" if include_unknown_availability else "available=1"
        )
        cursor = connection.execute(
            f"SELECT recording_id,embedding FROM recordings WHERE {condition} ORDER BY recording_id"
        )
        best = heapq.nsmallest(
            top_k,
            _scores(cursor, needle, dimensions, excluded),
            key=lambda item: (-item[0], item[1]),
        )
        results = []
        for score, rid in best:
            document = connection.execute(
                "SELECT document FROM recordings WHERE recording_id=?", (rid,)
            ).fetchone()[0]
            results.append({"recording_id": rid, "similarity": score, "recording": loads(document)})
    return {
        "schema_version": "1.0.0",
        "space_id": space,
        "dimensions": dimensions,
        "results": results,
        "availability_policy": "include_unknown"
        if include_unknown_availability
        else "confirmed_only",
    }
