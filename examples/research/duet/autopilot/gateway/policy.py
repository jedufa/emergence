"""Owner-local policy. Load on each admission, worker pass and API request."""
from dataclasses import dataclass
from datetime import datetime
import hmac
import json
import os
from pathlib import Path
import stat

from .wire import ID, fail, sha

SCOPES = frozenset({"read", "submit", "control", "analysis", "export"})
BUDGETS = ("max_logical_world_ticks", "max_gpu_seconds", "max_elapsed_seconds", "max_artifact_bytes", "max_cpu_seconds")


def private_file(path, limit=64 * 1024):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("configuration and credentials must be owner-only regular files")
        data = stream.read(limit + 1)
        if len(data) > limit:
            raise ValueError("owner configuration exceeds the size limit")
        return data


def deadline(value):
    date = datetime.fromisoformat(value)
    if date.utcoffset() is None:
        raise ValueError("timestamps require a time zone")
    return date.timestamp()


@dataclass(frozen=True)
class Principal:
    id: str
    scopes: frozenset[str]


class Policy:
    def __init__(self, path, *, relay=False):
        self.path = Path(path)
        self.relay = relay

    def load(self):
        try:
            return self._load()
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
            fail(503, "policy_unavailable", "Owner policy is unavailable or invalid.", retry=15)

    def _load(self):
        from .wire import unique
        data = json.loads(private_file(self.path), object_pairs_hook=unique)
        for principal, auth in data["principals"].items():
            if (not ID.fullmatch(principal) or len(bytes.fromhex(auth["token_sha256"])) != 32
                    or not isinstance(auth["scopes"], list) or set(auth["scopes"]) - SCOPES):
                raise ValueError("invalid principal")
            deadline(auth["expires_at"])
            if "replacement" in auth:
                replacement = auth["replacement"]
                if (set(replacement) != {"token_sha256", "expires_at"}
                        or len(bytes.fromhex(replacement["token_sha256"])) != 32
                        or replacement["token_sha256"] == auth["token_sha256"]):
                    raise ValueError("invalid credential replacement")
                deadline(replacement["expires_at"])
        if self.relay:
            return data
        for key in ("fixtures_enabled", "admission_enabled", "emergency_stop"):
            if type(data[key]) is not bool:
                raise ValueError("invalid policy switch")
        roots = data.get("monitor_roots", [])
        if (not isinstance(roots, list) or len(roots) > 16
                or any(not isinstance(root, str) or not Path(root).is_absolute() for root in roots)):
            raise ValueError("invalid monitoring roots")
        owner = data.get("monitor_owner")
        if owner is not None and (
                owner not in data["principals"] or "read" not in data["principals"][owner]["scopes"]):
            raise ValueError("invalid campaign history owner")
        reports = data.get("approved_report_sha256", [])
        if (not isinstance(reports, list) or len(reports) > 256 or any(
                not isinstance(digest, str) or len(digest) != 64 or len(bytes.fromhex(digest)) != 32
                for digest in reports)):
            raise ValueError("invalid report export approvals")
        if type(data.get("native_enabled", False)) is not bool:
            raise ValueError("invalid native admission switch")
        for identifier, rule in data.get("native_grants", {}).items():
            if (not ID.fullmatch(identifier) or rule["principal"] not in data["principals"]
                    or rule["templates"] != ["duet.vector4.panel.v1"]
                    or set(rule["budgets"]) != {"max_gpu_seconds", "max_elapsed_seconds", "max_artifact_bytes"}
                    or any(type(v) is not int or v <= 0 for v in rule["budgets"].values())):
                raise ValueError("invalid native grant")
            deadline(rule["expires_at"])
            limits = rule["native_limits"]
            if (limits["owner_priority"] != "always" or limits["max_concurrent_gpu_campaigns"] != 1
                    or any(type(limits[k]) is not int or limits[k] <= 0 for k in (
                        "max_attempts_per_job", "max_attempts", "max_queued_jobs"))
                    or limits["max_attempts_per_job"] > limits["max_attempts"]
                    or type(limits["summary_export"]) is not bool
                    or type(limits["autonomous_followup"]) is not bool):
                raise ValueError("invalid native limits")
        for principal, job_ids in data.get("read_access", {}).items():
            if (principal not in data["principals"] or not isinstance(job_ids, list)
                    or len(job_ids) > 100 or any(not ID.fullmatch(job) for job in job_ids)):
                raise ValueError("invalid delegated read access")
        for grant, rule in data["grants"].items():
            if (not ID.fullmatch(grant) or not ID.fullmatch(rule["principal"])
                    or type(rule["max_jobs"]) is not int or not 1 <= rule["max_jobs"] <= 10000
                    or set(rule["budgets"]) != set(BUDGETS)
                    or any(type(n) is not int or n <= 0 for n in rule["budgets"].values())):
                raise ValueError("invalid grant")
            deadline(rule["expires_at"])
            templates = rule.get("templates", ["duet.vector4.fixture.v1"])
            if (not isinstance(templates, list) or not templates or len(templates) != len(set(templates))
                    or set(templates) - {"duet.vector4.fixture.v1", "duet.vector4.panel.v1"}):
                raise ValueError("invalid grant templates")
            if "duet.vector4.panel.v1" in templates:
                limits = rule["native_limits"]
                expected = {"max_attempts_per_job", "max_attempts", "max_queued_jobs",
                            "max_concurrent_gpu_campaigns", "owner_priority", "autonomous_followup",
                            "summary_export"}
                if set(limits) != expected or any(
                        type(limits[k]) is not int or limits[k] <= 0 for k in (
                            "max_attempts_per_job", "max_attempts", "max_queued_jobs",
                            "max_concurrent_gpu_campaigns")):
                    raise ValueError("invalid native grant limits")
                if (limits["max_attempts_per_job"] > limits["max_attempts"]
                        or limits["max_concurrent_gpu_campaigns"] != 1
                        or limits["owner_priority"] != "always"
                        or type(limits["autonomous_followup"]) is not bool
                        or type(limits["summary_export"]) is not bool):
                    raise ValueError("unsupported native grant policy")
        return data


def credential_slots(record):
    yield record
    if "replacement" in record:
        yield record["replacement"]


def authenticate(policy, bearer, now):
    if not bearer or len(bearer) > 1024:
        fail(401, "authentication_required", "A current research credential is required.")
    digest = sha(bearer.encode("utf-8"))
    for name, auth in policy["principals"].items():
        if any(hmac.compare_digest(digest, slot["token_sha256"]) and now < deadline(slot["expires_at"])
               for slot in credential_slots(auth)):
            return Principal(name, frozenset(auth["scopes"]))
    fail(401, "authentication_required", "A current research credential is required.")


def authorized_principal(policy, name, now):
    record = policy["principals"].get(name)
    if record is None or not any(now < deadline(slot["expires_at"]) for slot in credential_slots(record)):
        fail(401, "authentication_required", "A current research credential is required.")
    return Principal(name, frozenset(record["scopes"]))


def grant_for(policy, owner, grant_id, now):
    grant = policy["grants"].get(grant_id) or policy.get("native_grants", {}).get(grant_id)
    if not grant or grant["principal"] != owner or now >= deadline(grant["expires_at"]):
        fail(403, "invalid_grant", "A current owner grant is required.")
    return grant
