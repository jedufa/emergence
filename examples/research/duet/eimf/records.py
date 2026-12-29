"""Canonical, content-bound, read-only exchange between EIMF and its consumers."""
import hashlib
import json
import math
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encode(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("ascii")


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def _unique(items):
    result = {}
    for key, value in items:
        require(key not in result, f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _finite(text):
    number = float(text)
    require(math.isfinite(number), "non-finite number")
    return number


def loads(text):
    return json.loads(text, object_pairs_hook=_unique, parse_float=_finite, parse_constant=_finite)


def load(path):
    return loads(Path(path).read_text(encoding="utf-8"))


def record(data, fields):
    require(type(data) is dict and data.keys() == set(fields.split()),
            f"expected exactly these fields: {fields}")


def integer(x, low, high):
    require(type(x) is int and low <= x <= high, f"expected integer in [{low}, {high}]")
    return x


def seal(kind, payload):
    """Bind exact public fields. A checksum is not an issuer signature."""
    body = dict(schema=f"eimf.{kind}.v1", execution_authority=False, payload=payload)
    return dict(**body, sha256=digest(body))


def unseal(data, kind):
    record(data, "schema execution_authority payload sha256")
    require(data["schema"] == f"eimf.{kind}.v1" and data["execution_authority"] is False,
            "unsupported schema or attempted authority change")
    require(seal(kind, data["payload"])["sha256"] == data["sha256"], "record digest mismatch")
    return data["payload"]
