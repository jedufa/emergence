"""CLI and programmatic client for the gateway wire contract."""
import base64
import hashlib
import ipaddress
import json
from pathlib import Path
import tempfile
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request

from . import wire
from .policy import private_file
from .transport import opener, upstream_result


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
    def __init__(self, base_url, bearer):
        self.base = origin(base_url)
        self.bearer = bearer

    @classmethod
    def from_config(cls, path):
        data = json.loads(private_file(path))
        return cls(data["origin"], data["token"])

    def call(self, operation_id, *, resource_id=None, query=None, body=None):
        for path, methods in wire.SPEC["paths"].items():
            for method, spec in methods.items():
                if spec.get("operationId") == operation_id:
                    return self._call(method.upper(), path, resource_id, query, body)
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
            with opener().open(request, timeout=10) as response:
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
        wire.validate(entry["content"]["application/json"]["schema"], response)
        return status, response

    def download(self, artifact_id, output):
        status, meta = self.call("get_artifact", resource_id=artifact_id)
        if status != 200 or meta["id"] != artifact_id:
            raise ValueError("artifact unavailable")
        output = Path(output)
        digest = hashlib.sha256()
        position = 0
        with tempfile.TemporaryDirectory(prefix=".erg-download-", dir=output.parent) as tmp:
            staged = Path(tmp) / "download"
            with staged.open("xb") as stream:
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
