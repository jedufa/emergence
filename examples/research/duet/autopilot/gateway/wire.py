"""The OpenAPI draft is the request schema authority."""
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

from jsonschema import Draft202012Validator

MOUNT = "/emergence/api/v1"
REQUEST_BYTES = 64 * 1024
RESPONSE_BYTES = 1024 * 1024
CHUNK_BYTES = 128 * 1024
SUMMARY_BYTES = 32 * 1024
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", re.ASCII)
SPEC = json.loads((Path(__file__).resolve().parents[1] / "remote_gateway.openapi.json").read_bytes())


class Error(Exception):
    def __init__(self, status, code, message, *, revision=None, retry=None):
        super().__init__(message)
        self.status, self.code, self.revision, self.retry = status, code, revision, retry
        self.request_id = None

    def body(self, request_id=None):
        return dict(code=self.code, message=str(self), request_id=request_id or self.request_id,
                    retryable=self.retry is not None, current_revision=self.revision,
                    retry_after_seconds=self.retry)


def fail(status, code, message, **kwargs):
    raise Error(status, code, message, **kwargs)


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def check_tree(value, depth=0):
    if depth > 16:
        raise ValueError("JSON too deeply nested")
    if isinstance(value, dict):
        for key, child in value.items():
            check_tree(key, depth + 1)
            check_tree(child, depth + 1)
    elif isinstance(value, list):
        for child in value:
            check_tree(child, depth + 1)
    elif isinstance(value, str):
        value.encode("utf-8")
    elif isinstance(value, float):
        raise ValueError("requests use exact integers")


def decode(raw):
    if len(raw) > REQUEST_BYTES:
        fail(413, "request_size", "Request exceeds the byte limit.")
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
        check_tree(value)
        return value
    except (ValueError, RecursionError):
        fail(400, "invalid_json", "Expected bounded UTF-8 JSON with unique keys and exact integers.")


def validator(schema):
    return Draft202012Validator({**schema, "components": SPEC["components"]},
                                format_checker=Draft202012Validator.FORMAT_CHECKER)


def validate(schema, value):
    error = next(validator(schema).iter_errors(value), None)
    if error is not None:
        field = ".".join(str(item) for item in list(error.absolute_path)[:8]) or "request"
        fail(422, "invalid_request", f"Contract validation failed at {field}.")


def operation(method, target):
    method = method.lower()
    if (len(target) > 2048 or any(ord(char) < 33 or ord(char) > 126 for char in target)
            or not target.startswith("/") or target.startswith("//") or "#" in target):
        fail(400, "invalid_target", "Invalid request target.")
    parts = urlsplit(target)
    path = parts.path
    if "%" in path or "\\" in path or not path.startswith(MOUNT + "/"):
        fail(404, "not_found", "Route unavailable.")
    actual = path[len(MOUNT) + 1:].split("/")
    for pattern, methods in SPEC["paths"].items():
        required = pattern[1:].split("/")
        if method not in methods or len(actual) != len(required):
            continue
        path_id = None
        for expected, supplied in zip(required, actual):
            if expected == "{id}" and ID.fullmatch(supplied):
                path_id = supplied
            elif expected != supplied:
                break
        else:
            spec = methods[method]
            try:
                pairs = parse_qsl(parts.query, keep_blank_values=True, strict_parsing=True,
                                  max_num_fields=8, errors="strict")
                query = unique(pairs)
            except ValueError:
                fail(400, "invalid_query", "Invalid or repeated query parameter.")
            allowed = {p["name"]: p for p in spec["parameters"] if p["in"] == "query"}
            if query.keys() - allowed.keys():
                fail(400, "invalid_query", "Unrecognized query parameter.")
            for name, parameter in allowed.items():
                if parameter.get("required") and name not in query:
                    fail(400, "invalid_query", "Missing query parameter.")
            for name, value in query.items():
                schema = allowed[name]["schema"]
                if schema.get("type") == "integer":
                    if not re.fullmatch(r"[0-9]{1,16}", value, re.ASCII):
                        fail(400, "invalid_query", "Invalid integer query parameter.")
                    query[name] = int(value)
                validate(schema, query[name])
            return spec, path_id, query
    fail(404, "not_found", "Route unavailable.")
