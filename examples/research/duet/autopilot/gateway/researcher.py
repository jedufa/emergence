"""Researcher-side workflow: inspect, freeze, submit, reconnect and verify.

Uses the same typed Client as the low-level gateway CLI. No local execution,
grant creation, implicit backend switching or credential in a continuation.
"""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import uuid
import zipfile

from . import wire
from .client import Client
from .policy import private_file

NATIVE = "duet.vector4.panel.v1"
FIXTURE = "duet.vector4.fixture.v1"
FINAL = {"completed", "failed", "cancelled", "quarantined", "interrupted", "paused", "unknown"}
TERMINAL_COMMAND = {"applied", "rejected", "failed"}
MODES = {"blank": 0, "copy": 1, "fresh": 2}
SCHEMA = "erg_researcher_continuation_v1"


class ResearcherError(ValueError):
    """Static, user-facing workflow validation error."""


class ResponseError(Exception):
    """Only bounded protocol metadata crosses the CLI error boundary."""
    def __init__(self, status, data):
        self.status = status
        self.code = data.get("code", "unexpected_status")
        self.retry_after = data.get("retry_after_seconds")
        super().__init__(f"Gateway HTTP {status}: {self.code}")


def read(client, operation, *, expected=200, **kwargs):
    status, data = client.call(operation, **kwargs)
    if status != expected:
        raise ResponseError(status, data)
    return data


def request_id(kind):
    return "erg-" + kind + "-" + uuid.uuid4().hex


def choose_template(capabilities, template):
    options = [c for c in capabilities["templates"] if c["template"] == template]
    if len(options) != 1:
        raise ResearcherError("template not uniquely advertised")
    cap = options[0]
    if not cap["enabled"] or not cap["engine_sha256"] or not cap["source_revision"]:
        raise ResearcherError("template not enabled")
    if template == NATIVE and (cap["execution_kind"] != "gpu" or cap["rehearsal_state"] != "passed"):
        raise ResearcherError("GPU route is not rehearsed")
    if template == FIXTURE and cap["execution_kind"] != "cpu":
        raise ResearcherError("fixture route differs")
    if "duet.matched_survival.v1" not in cap["analysis_ids"]:
        raise ResearcherError("required analysis unavailable")
    return cap


def build_proposal(spec, capabilities):
    """Expand a compact, explicit panel file; all defaults appear in frozen plan.

    The server enforces the real cohort, supported parameters and resources.
    No grant or scientific result is inferred by this function.
    """
    required = {"question", "hypothesis", "alternative", "prediction", "falsifier",
                "founders", "arms", "control_arm", "budget"}
    optional = {"template", "engine_sha256", "prefix_ticks", "challenge_ticks",
                "max_batch_width", "design_role", "parent_job_id", "parent_snapshot_id", "question_id"}
    if not isinstance(spec, dict) or not required <= spec.keys() or spec.keys() - (required | optional):
        raise ResearcherError("compact panel contains missing or unknown fields")
    template = spec.get("template", NATIVE)
    if template not in (NATIVE, FIXTURE):
        raise ResearcherError("unsupported panel template; no backend substitution")
    cap = choose_template(capabilities, template)
    if spec.get("engine_sha256", cap["engine_sha256"]) != cap["engine_sha256"]:
        raise ResearcherError("requested engine differs from advertised engine")
    arms = []
    for arm in spec["arms"]:
        if isinstance(arm, str):
            if arm not in MODES:
                raise ResearcherError("unknown shorthand arm")
            arms.append(dict(arm_id=arm, mode=MODES[arm], law=0, intervention=0))
        else:
            arms.append(arm)
    params = dict(founders=spec["founders"], fields_per_founder=1, arms=arms,
                  control_arm=spec["control_arm"], prefix_ticks=spec.get("prefix_ticks", 57600),
                  challenge_ticks=spec.get("challenge_ticks", 14400),
                  max_batch_width=spec.get("max_batch_width", 128))
    wire.validate({"$ref": "#/components/schemas/PanelParameters"}, params)
    ids = [a["arm_id"] for a in arms]
    if len(ids) != len(set(ids)) or params["control_arm"] not in ids:
        raise ResearcherError("control must identify one unique arm")
    ceiling = params["founders"] * len(arms) * (params["prefix_ticks"] + params["challenge_ticks"])
    budget = dict(spec["budget"])
    # The exact ceiling is calculated, not silently reduced. Every other
    # cap is explicitly supplied by the researcher and rechecked locally.
    budget.setdefault("max_logical_world_ticks", ceiling)
    proposal = {k: spec[k] for k in ("question", "hypothesis", "alternative", "prediction", "falsifier")}
    proposal.update(template=template, engine_sha256=cap["engine_sha256"],
                    design_role=spec.get("design_role", "exploratory"),
                    analysis_id="duet.matched_survival.v1", parameters=params, budget=budget,
                    **{k: spec.get(k) for k in ("parent_job_id", "parent_snapshot_id", "question_id")})
    wire.validate({"$ref": "#/components/schemas/PanelProposal"}, proposal)
    if budget["max_logical_world_ticks"] < ceiling:
        raise ResearcherError("logical tick budget is below the frozen assignment ceiling")
    return proposal, cap


def safe_write(path, data):
    """Private, crash-durable replacement; never store the credential."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        private_file(path, wire.RESPONSE_BYTES * 4)
    fd, name = tempfile.mkstemp(prefix=".erg-state-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(wire.encode(data))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        dfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    finally:
        if os.path.exists(name):
            os.unlink(name)


@contextmanager
def locked_state(path):
    path = Path(path)
    # Prevent two clients from creating different submission IDs for a
    # continuation. Use an owner-only lock outside the checkout.
    lock = path.with_name(path.name + ".lock")
    fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+b") as stream:
        private_file(lock, 64)
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ResearcherError("continuation already in use") from None
        yield path


def load_state(path):
    data = json.loads(private_file(path, wire.RESPONSE_BYTES * 4), object_pairs_hook=wire.unique)
    if data["schema"] != SCHEMA:
        raise ResearcherError("unsupported continuation version")
    return data


def command_current(client, receipt, deadline, *, pause=2):
    if receipt["state"] in TERMINAL_COMMAND and (receipt["state"] != "applied" or
            receipt.get("plan_id") is not None):
        return receipt["state"], receipt, None, None
    while True:
        response = read(client, "get_command", resource_id=receipt["command_id"])
        original = response["receipt"]
        for key in ("command_id", "request_id"):
            if original[key] != receipt[key]:
                raise ResearcherError("command receipt identity differs")
        state = response["current_state"]
        if state in TERMINAL_COMMAND or time.monotonic() >= deadline:
            return state, original, response.get("plan_id"), response.get("error")
        time.sleep(min(pause, max(0, deadline - time.monotonic())))


def same_plan(plan, state):
    proposal = state["preflight_request"]["proposal"]
    cap = state["capability"]
    if (plan["id"] != state["plan_id"] or plan["proposal"] != proposal
            or plan["engine_sha256"] != cap["engine_sha256"]
            or plan["source_revision"] != cap["source_revision"]
            or plan["registry_revision"] != state["registry_revision"]):
        raise ResearcherError("returned immutable plan differs from the requested design")


def compact_plan(plan):
    return {k: plan[k] for k in ("id", "state", "plan_sha256", "native_plan_sha256",
                                "source_revision", "engine_sha256", "expires_at", "estimate", "holds",
                                "proposal")}


def rate(ticks, seconds):
    return round(ticks / seconds, 1) if ticks is not None and seconds is not None and seconds > 0 else None


def compact_job(job):
    p = job["progress"]
    return dict(job_id=job["id"], state=job["state"], audit_state=job["audit_state"],
                template=job["template_or_analysis"], revision=job["revision"],
                plan_id=job["plan_id"], plan_sha256=job["plan_sha256"],
                source_revision=job["source_revision"], engine_sha256=job["engine_sha256"],
                snapshot_id=job["latest_snapshot_id"], native_receipt_sha256=job["verified_receipt_sha256"],
                terminal_reason=job["terminal_reason"], holds=job["holds"],
                rows={k: p[k] for k in ("assigned_rows", "committed_rows", "in_flight_rows", "committed_batches")},
                performance={**{k: p[k] for k in ("logical_world_ticks", "physical_world_ticks",
                            "active_batch_seconds", "elapsed_seconds", "attempted_gpu_seconds",
                            "charged_gpu_seconds", "failed_attempts", "eta_seconds", "eta_method")},
                    "physical_ticks_per_active_batch_second": rate(p["physical_world_ticks"], p["active_batch_seconds"]),
                    "logical_ticks_per_active_batch_second": rate(p["logical_world_ticks"], p["active_batch_seconds"]),
                    "physical_ticks_per_reported_elapsed_second": rate(p["physical_world_ticks"], p["elapsed_seconds"])},
                updated_at=job["updated_at"])


def inspect(client, job, *, evidence=None):
    """Read the exact immutable job snapshot; keep qualifiers and denominator data."""
    out = compact_job(job)
    snapshot = job["latest_snapshot_id"]
    out["summary"] = None
    if snapshot is None or job["state"] not in FINAL:
        return out
    summary = read(client, "get_summary", resource_id=job["id"], query={"snapshot_id": snapshot})
    if (summary["job_id"] != job["id"] or summary["snapshot_id"] != snapshot
            or summary["plan_sha256"] != job["plan_sha256"]
            or summary["source_revision"] != job["source_revision"]
            or summary["audit_state"] != job["audit_state"]
            or summary["assigned_rows"] != job["progress"]["assigned_rows"]
            or summary["committed_rows"] != job["progress"]["committed_rows"]):
        raise ResearcherError("summary identity or counters differ from job")
    if job["audit_state"] == "verified_complete" and (
            not job["verified_receipt_sha256"] or
            summary["native_receipt_sha256"] != job["verified_receipt_sha256"] or
            summary["assigned_rows"] != summary["committed_rows"]):
        raise ResearcherError("verified completion lacks matching native receipt or assigned rows")
    out["summary"] = summary
    if evidence is not None:
        # Only the small approved summary is selected; full binary export
        # remains the explicit low-level download operation.
        candidates = []
        for aid in summary["artifact_ids"]:
            meta = read(client, "get_artifact", resource_id=aid)
            if (meta["kind"] == "summary" and meta["export_class"] == "research_summary"
                    and meta["job_id"] == job["id"] and meta["snapshot_id"] == snapshot
                    and meta["source_receipt_sha256"] == summary["native_receipt_sha256"]
                    and meta["size_bytes"] <= wire.SUMMARY_BYTES):
                candidates.append(meta)
        if len(candidates) != 1:
            raise ResearcherError("one approved bounded summary artifact required")
        meta = candidates[0]
        if Path(evidence).exists():
            # Reconnecting the same evidence download is safe, but never
            # replace an existing different file or follow a symlink.
            data = private_file(evidence, wire.SUMMARY_BYTES)
            if len(data) != meta["size_bytes"] or hashlib.sha256(data).hexdigest() != meta["sha256"]:
                raise ResearcherError("existing evidence differs")
        else:
            downloaded = client.download(meta["id"], evidence, expected=meta, max_bytes=wire.SUMMARY_BYTES)
            if downloaded != meta:
                raise ResearcherError("download manifest differs")
        out["evidence"] = {"artifact_id": meta["id"], "size_bytes": meta["size_bytes"],
                           "sha256": meta["sha256"], "verified": True}
    return out


def overview(client):
    dossier = read(client, "research_resume")
    caps = read(client, "list_capabilities")
    # Keep grants as informational records only. Selection/approval stays
    # outside this workflow; never use fixture grants for native jobs.
    return {"observed_at": dossier["observed_at"], "host_state": dossier["host_state"],
            "native_admission_enabled": dossier["native_admission_enabled"],
            "fixture_admission_enabled": dossier["fixture_admission_enabled"],
            "holds": dossier["holds"], "native_grants": dossier.get("native_grants"),
            "fixture_grants": dossier["grants"], "templates": caps["templates"],
            "recent_jobs": dossier["recent_jobs"]}


def advance(client, path, *, spec=None, submit=False, grant=None, wait_seconds=120,
            poll_seconds=15, evidence=None):
    """Advance a durable workflow using exact replay IDs after lost replies.

    No job is launched unless submit is explicit. Once submission intent
    is durably recorded, reconnecting resumes the same request, never a new
    logical experiment. A held/rejected/expired plan is returned, not changed.
    """
    if not 0 <= wait_seconds <= 3600 or not 5 <= poll_seconds <= 120:
        raise ResearcherError("invalid bounded polling interval")
    deadline = time.monotonic() + wait_seconds
    with locked_state(path) as path:
        if path.exists() or path.is_symlink():
            state = load_state(path)
            if spec is not None:
                raise ResearcherError("continuation already exists; omit spec to reconnect")
            if state["origin"] != client.base:
                raise ResearcherError("continuation belongs to another gateway")
        else:
            if spec is None:
                raise ResearcherError("new continuation requires a compact panel")
            capabilities = read(client, "list_capabilities")
            proposal, cap = build_proposal(spec, capabilities)
            state = dict(schema=SCHEMA, origin=client.base, capability=cap,
                         registry_revision=capabilities["registry_revision"],
                         preflight_request=dict(request_id=request_id("preflight"), proposal=proposal))
            safe_write(path, state)
        # Persist an explicit submit intent before preflight. If we disconnect
        # while it is being applied, reconnection retains this exact authority
        # and never selects a different grant or creates a new proposal.
        if submit:
            if not grant or not wire.ID.fullmatch(grant):
                raise ResearcherError("explicit existing grant ID is required for submit")
            if state.get("submit_grant", grant) != grant:
                raise ResearcherError("continuation already has a different approved grant")
            state["submit_grant"] = grant
            safe_write(path, state)
        elif grant is not None and grant != state.get("submit_grant"):
            raise ResearcherError("grant requires explicit submit intent")
        if "preflight_receipt" not in state:
            receipt = read(client, "preflight_experiment", expected=202, body=state["preflight_request"])
            if receipt["request_id"] != state["preflight_request"]["request_id"]:
                raise ResearcherError("preflight request identity differs")
            state["preflight_receipt"] = receipt
            safe_write(path, state)
        if "plan_id" not in state:
            current, receipt, resolved, error = command_current(client, state["preflight_receipt"], deadline)
            if current != "applied":
                return {"phase": "preflight", "command_state": current,
                        "command_id": receipt["command_id"], "request_id": receipt["request_id"], "error": error}
            state["plan_id"] = resolved or receipt["plan_id"]
            if not state["plan_id"]:
                raise ResearcherError("command applied without resolved plan")
            safe_write(path, state)
        if "submit_request" not in state:
            plan = read(client, "get_plan", resource_id=state["plan_id"])
            same_plan(plan, state)
            result = {"phase": "plan", "plan": compact_plan(plan), "submitted": False}
            if "submit_grant" not in state or plan["state"] != "ready" or plan["holds"]:
                return result
            state["submit_request"] = dict(request_id=request_id("submit"), plan_id=plan["id"],
                                           plan_sha256=plan["plan_sha256"], grant_id=state["submit_grant"])
            safe_write(path, state)
        if grant is not None and grant != state["submit_request"]["grant_id"]:
            raise ResearcherError("continuation already has a different approved grant")
        if "submit_receipt" not in state:
            receipt = read(client, "submit_experiment", expected=202, body=state["submit_request"])
            if (receipt["request_id"] != state["submit_request"]["request_id"]
                    or receipt["plan_id"] != state["plan_id"]):
                raise ResearcherError("submission receipt differs")
            state["submit_receipt"] = receipt
            safe_write(path, state)
        if "job_id" not in state:
            current, receipt, _, error = command_current(client, state["submit_receipt"], deadline)
            if current != "applied":
                return {"phase": "submission", "command_state": current,
                        "command_id": receipt["command_id"], "request_id": receipt["request_id"], "error": error}
            if not receipt["job_id"]:
                raise ResearcherError("submission applied with no job ID")
            state["job_id"] = receipt["job_id"]
            safe_write(path, state)
        while True:
            job = read(client, "get_job", resource_id=state["job_id"])
            if (job["id"] != state["job_id"] or job["plan_id"] != state["plan_id"]
                    or job["plan_sha256"] != state["submit_request"]["plan_sha256"]
                    or job["engine_sha256"] != state["capability"]["engine_sha256"]):
                raise ResearcherError("job identity differs from submission")
            if job["state"] in FINAL or job["state"] == "held" or time.monotonic() >= deadline:
                return {"phase": "job", **inspect(client, job, evidence=evidence)}
            time.sleep(min(poll_seconds, max(0, deadline - time.monotonic())))


def bundle(destination):
    """Portable, allowlisted client source bundle; excludes state and credentials."""
    root = Path(__file__).resolve().parent
    with zipfile.ZipFile(destination, "x", zipfile.ZIP_DEFLATED) as z:
        for name in ("__init__.py", "client.py", "researcher.py", "wire.py", "policy.py", "transport.py"):
            z.write(root / name, "gateway/" + name)
        z.write(root.parent / "remote_gateway.openapi.json", "remote_gateway.openapi.json")
        z.writestr("researcher.py", "from gateway.researcher import main\nraise SystemExit(main())\n")
        z.writestr("README.txt", "Requires Python 3 and jsonschema. Extract into a fresh directory.\n"
                   "Run python researcher.py --help. Use a private config outside this bundle.\n")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pretty", action="store_true", help="format JSON for humans")
    sub = cli.add_subparsers(dest="command", required=True)
    for name in ("overview", "panel", "job"):
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path, required=True)
        if name == "panel":
            p.add_argument("--state", type=Path, required=True)
            p.add_argument("--spec", type=Path, help="compact JSON panel; omit to reconnect")
            p.add_argument("--submit", action="store_true", help="explicitly submit using an existing grant")
            p.add_argument("--grant")
            p.add_argument("--wait", type=int, default=120, help="maximum polling duration in seconds")
            p.add_argument("--poll", type=int, default=15)
            p.add_argument("--evidence", type=Path, help="optional bounded summary download")
        elif name == "job":
            p.add_argument("id")
            p.add_argument("--evidence", type=Path)
    p = sub.add_parser("bundle")
    p.add_argument("output", type=Path)
    args = cli.parse_args(argv)
    try:
        if args.command == "bundle":
            bundle(args.output)
            print(json.dumps({"created": args.output.name, "contains_credentials": False}))
            return 0
        started = time.monotonic()
        client = Client.from_config(args.config)
        if args.command == "overview":
            result = overview(client)
        elif args.command == "job":
            result = inspect(client, read(client, "get_job", resource_id=args.id), evidence=args.evidence)
        else:
            spec = None
            if args.spec:
                with args.spec.open("rb") as stream:
                    spec = wire.decode(stream.read(wire.REQUEST_BYTES + 1))
            result = advance(client, args.state, spec=spec, submit=args.submit, grant=args.grant,
                             wait_seconds=args.wait, poll_seconds=args.poll, evidence=args.evidence)
        result["client_metrics"] = {**client.metrics, "api_seconds": round(client.metrics["api_seconds"], 3),
                                    "invocation_seconds": round(time.monotonic() - started, 3)}
        print(json.dumps(result, ensure_ascii=False, indent=2 if args.pretty else None,
                         separators=None if args.pretty else (",", ":"), allow_nan=False))
        if result.get("command_state") in {"rejected", "failed"} or result.get("state") in {
                "failed", "quarantined", "interrupted", "cancelled"}:
            return 2
        return 0
    except ResponseError as error:
        print(json.dumps({"error": str(error), "retry_after_seconds": error.retry_after,
                          "continuation_preserved": args.command == "panel"}), file=sys.stderr)
        return 1
    except ResearcherError as error:
        print(str(error), file=sys.stderr)
        return 1
    except wire.Error as error:
        print(json.dumps({"error": error.code, "message": str(error)}), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Client stopped; use the same private continuation to reconnect.", file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, TypeError):
        # Do not expose paths, credentials, raw errors or secret-bearing data.
        print("Research workflow could not advance. Check input, connectivity and saved continuation.",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
