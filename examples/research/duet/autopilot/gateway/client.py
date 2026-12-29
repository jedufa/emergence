"""CLI and programmatic client for the gateway wire contract."""
import base64
import hashlib
import ipaddress
import json
import os
import re
from pathlib import Path
import tempfile
import time
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, build_opener

from . import wire
from .policy import private_file
from .transport import NoRedirect, opener, upstream_result


def origin(value, *, loopback_only=False):
    parsed = urlsplit(value)
    try:
        loopback = ipaddress.ip_address(parsed.hostname or "").is_loopback
    except ValueError:
        loopback = False
    if (parsed.username or parsed.password or not parsed.hostname or parsed.query or parsed.fragment
            or parsed.path not in ("", "/") or parsed.scheme not in {"http", "https"}
            or (parsed.scheme == "http" and not loopback) or (loopback_only and not loopback)):
        raise ValueError("use an HTTPS origin or an explicit loopback HTTP origin")
    return value.rstrip("/")


class Client:
    def __init__(self, base_url, bearer, *, use_environment_proxy=False):
        self.base = origin(base_url)
        if not isinstance(bearer, str) or not bearer or len(bearer) > 1024 or any(
                ord(c) < 33 or ord(c) > 126 for c in bearer):
            raise ValueError("invalid research credential")
        if type(use_environment_proxy) is not bool:
            raise ValueError("proxy option must be boolean")
        if use_environment_proxy and urlsplit(self.base).scheme != "https":
            raise ValueError("an environment proxy requires a TLS gateway origin")
        self.bearer = bearer
        # The relay/host transport retains its no-proxy behavior. This is
        # client-only, explicit and still refuses redirects and verifies TLS.
        self._opener = build_opener(NoRedirect()) if use_environment_proxy else opener()
        self.metrics = dict(api_calls=0, read_calls=0, mutation_calls=0, api_seconds=0.0)

    @classmethod
    def from_config(cls, path):
        data = json.loads(private_file(path), object_pairs_hook=wire.unique)
        if ("token" in data) == ("token_env" in data):
            raise ValueError("configure exactly one token or token_env")
        if "token_env" in data:
            name = data["token_env"]
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise ValueError("invalid credential environment name")
            bearer = os.environ.get(name)
        else:
            bearer = data["token"]
        return cls(data["origin"], bearer, use_environment_proxy=data.get("use_environment_proxy", False))

    def call(self, operation_id, *, resource_id=None, query=None, body=None):
        for path, methods in wire.SPEC["paths"].items():
            for method, spec in methods.items():
                if spec.get("operationId") == operation_id:
                    start = time.monotonic()
                    self.metrics["api_calls"] += 1
                    self.metrics["read_calls" if method == "get" else "mutation_calls"] += 1
                    try:
                        return self._call(method.upper(), path, resource_id, query, body)
                    finally:
                        self.metrics["api_seconds"] += time.monotonic() - start
        raise ValueError("unknown research operation")

    def _call(self, method, path, resource_id, query, body):
        if resource_id is not None:
            if not wire.ID.fullmatch(resource_id) or "{id}" not in path:
                raise ValueError("invalid resource ID")
            path = path.replace("{id}", resource_id)
        if "{id}" in path:
            raise ValueError("resource ID required")
        target = wire.MOUNT + path
        if query:
            target += "?" + urlencode(query)
        spec, _, _ = wire.operation(method, target)
        headers = {"Authorization": "Bearer " + self.bearer}
        raw = None
        if body is not None:
            wire.validate(spec["requestBody"]["content"]["application/json"]["schema"], body)
            raw = wire.encode(body)
            headers["Content-Type"] = "application/json"
        request = Request(self.base + target, data=raw, headers=headers, method=method)
        try:
            with self._opener.open(request, timeout=15) as response:
                status, data, _ = upstream_result(response)
        except HTTPError as error:
            with error:
                status, data, _ = upstream_result(error)
        entry = spec["responses"].get(str(status))
        if not entry:
            raise ValueError("unexpected response status")
        if "$ref" in entry:
            entry = wire.SPEC["components"]["responses"][entry["$ref"].split("/")[-1]]
        response = json.loads(data, object_pairs_hook=wire.unique)
        schema = entry["content"]["application/json"]["schema"]
        # The deployed native-admission resume extension may precede the
        # public fixture contract. Validate the known response and the
        # bounded informational extension, never use it as authority.
        if (path == "/research/resume" and status == 200 and isinstance(response, dict)
                and "native_grants" in response
                and "native_grants" not in wire.SPEC["components"]["schemas"]["ResearchResume"]["properties"]):
            native = response["native_grants"]
            wire.validate(schema, {k: v for k, v in response.items() if k != "native_grants"})
            wire.validate({"type": "array", "maxItems": 16, "items": {
                "type": "object", "required": ["id", "expires_at", "attempts_remaining",
                    "remaining_gpu_seconds", "remaining_wall_seconds", "remaining_storage_bytes"],
                "properties": {"id": {"type": "string", "maxLength": 96},
                    "expires_at": {"type": "string", "format": "date-time"},
                    **{k: {"type": "integer", "minimum": 0} for k in (
                        "attempts_remaining", "remaining_gpu_seconds",
                        "remaining_wall_seconds", "remaining_storage_bytes")}}}}, native)
        else:
            wire.validate(schema, response)
        return status, response

    def download(self, artifact_id, output, *, expected=None, max_bytes=None):
        status, meta = self.call("get_artifact", resource_id=artifact_id)
        if status != 200 or meta["id"] != artifact_id:
            raise ValueError("artifact unavailable")
        if (expected is not None and meta != expected) or (
                max_bytes is not None and meta["size_bytes"] > max_bytes):
            raise ValueError("artifact manifest or size differs from selection")
        output = Path(output)
        digest = hashlib.sha256()
        position = 0
        with tempfile.TemporaryDirectory(prefix=".erg-download-", dir=output.parent) as tmp:
            staged = Path(tmp) / "download"
            with os.fdopen(os.open(staged, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as stream:
                while position < meta["size_bytes"]:
                    status, part = self.call("read_artifact_chunk", resource_id=artifact_id,
                                             query=dict(offset=position, length=meta["chunk_max_bytes"]))
                    if status != 200 or (part["artifact_id"], part["artifact_sha256"], part["total_bytes"], part["offset"]) != (
                            artifact_id, meta["sha256"], meta["size_bytes"], position):
                        raise ValueError("artifact changed or response identity differs")
                    raw = base64.b64decode(part["data_base64"], validate=True)
                    if not raw or len(raw) != part["bytes"] or wire.sha(raw) != part["chunk_sha256"]:
                        raise ValueError("artifact chunk integrity failed")
                    position += len(raw)
                    expected = position if position < meta["size_bytes"] else None
                    if position > meta["size_bytes"] or part["next_offset"] != expected:
                        raise ValueError("artifact chunk boundary differs")
                    digest.update(raw)
                    stream.write(raw)
            if position != meta["size_bytes"] or digest.hexdigest() != meta["sha256"]:
                raise ValueError("artifact integrity failed")
            output.hardlink_to(staged)
        return meta
