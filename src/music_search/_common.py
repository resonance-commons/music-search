"""Local JSON and vector trust boundaries; no network or model loading."""

import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def _constant(value):
    raise ValueError("Non-finite JSON constants are forbidden")


def loads(text):
    return json.loads(text, parse_constant=_constant, object_pairs_hook=_pairs)


def read_json(path):
    return loads(Path(path).read_text(encoding="utf-8-sig"))


def read_events(path):
    return [
        loads(line)
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def write_json(value, path=None, *, force=False):
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if path is None:
        sys.stdout.write(text)
        return
    destination = Path(path)
    if destination.is_symlink():
        raise ValueError("Refusing a symbolic-link output")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".result-", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        if force:
            os.replace(temporary, destination)
        else:
            os.link(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)


def identifier(value, field="recording_id"):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def vector(embedding):
    if not isinstance(embedding, dict):
        raise ValueError("embedding must be an object")
    space = identifier(embedding.get("space_id"), "space_id")
    dimensions = embedding.get("dimensions")
    if type(dimensions) is not int or not 1 <= dimensions <= 65536:
        raise ValueError("dimensions must be an integer between 1 and 65536")
    values = embedding.get("values")
    if not isinstance(values, list) or len(values) != dimensions:
        raise ValueError("embedding values must match dimensions")
    if any(type(x) not in (int, float) for x in values):
        raise ValueError("embedding values must be numbers, not booleans or strings")
    try:
        array = np.asarray(values, dtype=np.float64)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("embedding values cannot be represented as finite floats") from exc
    if not np.isfinite(array).all():
        raise ValueError("embedding values must be finite")
    scale = float(np.max(np.abs(array)))
    if scale == 0:
        raise ValueError("zero embeddings are unavailable, not searchable")
    normalized = array / scale
    normalized /= np.linalg.norm(normalized)
    return space, dimensions, normalized


def schema_version(value, field="schema_version"):
    if not isinstance(value, str):
        raise ValueError(f"{field} is required")
    parts = value.split(".")
    if len(parts) != 3 or any(not part.isdigit() for part in parts) or parts[0] != "1":
        raise ValueError(f"Unsupported {field}; expected major version 1")


def recordings(payload):
    if isinstance(payload, dict):
        schema_version(payload.get("schema_version"))
        if "recordings" in payload:
            payload = payload["recordings"]
        elif "results" in payload:
            entries = payload["results"]
            if not isinstance(entries, list) or any(
                not isinstance(item, dict) or not isinstance(item.get("recording"), dict)
                for item in entries
            ):
                raise ValueError("Search results must contain recording objects")
            payload = [item["recording"] for item in entries]
    if not isinstance(payload, list):
        raise ValueError("Expected a recording array or recordings/search-results envelope")
    result = []
    seen = {}
    for record in payload:
        if not isinstance(record, dict):
            raise ValueError("Every recording must be an object")
        schema_version(record.get("schema_version"))
        rid = identifier(record.get("recording_id"))
        if record.get("recording_group_id") is not None:
            identifier(record["recording_group_id"], "recording_group_id")
        available = record.get("available")
        if available is not None and type(available) is not bool:
            raise ValueError("available must be true, false or null")
        # Validate complete documents before persistence or returning them as JSON.
        json.dumps(record, allow_nan=False)
        if rid in seen:
            if seen[rid] != record:
                raise ValueError("Conflicting duplicate recording_id")
            continue
        seen[rid] = record
        result.append(record)
    return result


def finite_number(value, field, *, minimum=None):
    try:
        valid = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{field} must be a finite number")
    if minimum is not None and value < minimum:
        raise ValueError(f"{field} is below its minimum")
    return value
