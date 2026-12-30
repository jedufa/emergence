"""Reconcile whole-root retirement with every nested lifecycle authority."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Callable

from . import artifact_lifecycle as lifecycle
from .root_retirement import RootRetirementError, canonical_sha256

_MANIFEST = "artifact_disposition_manifest.json"
_STORAGE = "storage_disposition_receipt.json"
_MARKERS = {_STORAGE, "artifact_lifecycle_contract.json", "run_passport.json"}
_CLEAR = ("released", "not_required")
_HOLDS = ("audit_hold_status", "qualification_hold_status")


def _zero(value: object) -> bool:
    return type(value) is int and value == 0


def _check_required_releases(contract: dict, manifest: dict) -> None:
    # "not_required" is a contract decision made before the run. Only
    # "released" can resolve a required hold at final retirement.
    for hold in _HOLDS:
        binding = hold.removesuffix("_status") + "_binding"
        if (contract["retention"][binding] == "required"
                and manifest["retention"].get(hold) != "released"):
            raise RootRetirementError(f"required hold lacks a release: {hold}")


def _check_manifest(base: Path, manifest: dict, members: dict[Path, dict], *, finalized: bool) -> None:
    inventory = manifest.get("inventory")
    summary = manifest.get("summary")
    retention = manifest.get("retention")
    if (
        manifest.get("runtime_root") != str(base)
        or manifest.get("run_id") != base.name
        or manifest.get("terminal_status") != "completed"
        or not isinstance(inventory, dict) or inventory.get("complete") is not True
        or not isinstance(summary, dict) or not _zero(summary.get("unresolved_rx_bytes"))
        or not isinstance(retention, dict) or any(retention.get(k) not in _CLEAR for k in _HOLDS)
        or any(not _zero(obj.get("live_reference_count", 0)) for obj in (summary, manifest))
        or manifest.get("live_reference_status", "none") != "none"
    ):
        raise RootRetirementError(f"unresolved, held, incomplete or mismatched disposition at {base}")
    if finalized and (not lifecycle.legacy_reconstruction_is_accepted_v1(manifest)
                      or manifest.get("inventory", {}).get("mode") != "producer_declared"
                      or manifest.get("lifecycle_profile") != lifecycle.SCIENCE_COMPACT):
        raise RootRetirementError(f"unverified or non-science disposition: {base}")
    selected = set()
    tree_members = {}
    if any(row.get("artifact_type") == "sealed_tree" for row in manifest["artifacts"]):
        for member in members:
            for parent in member.parents:
                if parent == base:
                    break
                if base in parent.parents:
                    tree_members.setdefault(parent, []).append(member)
    for row in manifest["artifacts"]:
        name = row.get("path")
        if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts:
            raise RootRetirementError(f"invalid disposition path at {base}")
        path = base / name
        if (
            path in selected or row.get("live_reference_status") != "none"
            or any(row.get(k) not in _CLEAR for k in _HOLDS)
            or row.get("exact_object_identity") is not True
            or not (
                (row.get("retention_class") in ("R0", "R1", "R2")
                 and row.get("disposition") == "RELEASE" and row.get("release_eligible") is True)
                or (finalized and row.get("retention_class") in ("R3", "R4", "R5")
                    and row.get("disposition") == "RETAIN_DURABLE")
            )
        ):
            raise RootRetirementError(f"protected, duplicated or referenced disposition artifact: {path}")
        if row.get("artifact_type") == "sealed_tree":
            subset = tree_members.get(path, [])
            entries = [
                {"path": str(child.relative_to(path)), "bytes": members[child]["bytes"],
                 "sha256": members[child]["sha256"]} for child in sorted(subset, key=str)
            ]
            if (not entries or selected.intersection(subset)
                    or canonical_sha256(entries) != row.get("tree_sha256")
                    or sum(e["bytes"] for e in entries) != row.get("bytes")):
                raise RootRetirementError(f"disposition tree identity differs: {path}")
            selected.update(subset)
            continue
        member = members.get(path)
        if (member is None or member["sha256"] != row.get("sha256")
                or type(row.get("bytes")) is not int or row["bytes"] != member["bytes"]):
            raise RootRetirementError(f"disposition artifact identity differs: {path}")
        selected.add(path)
    observed = {path for path in members if base in path.parents} - {base / _MANIFEST, base / _STORAGE}
    if selected != observed or not selected:
        raise RootRetirementError(f"disposition does not cover the complete run at {base}")
    # The retention runbook distinguishes final report-only retirement
    # (after all consumers finish) from ordinary selective pruning. Only a
    # bound, finalized science owner can use the former. For ordinary prune
    # select every row, since the actuator removes the entire directory.
    if not finalized:
        lifecycle.disposition_manifest_authorizes_prune_v1(
            manifest, selected_paths=[row["path"] for row in manifest["artifacts"]]
        )


def validate_report_dispositions(
    inventory: dict, read_json: Callable, *, run_id: str, report_sha256: str, source_commit: str,
) -> None:
    """Check the very bytes sealed by the actuator, including nested runs.

    Standalone authored reports may own unmanaged scratch. A science owner,
    passport, storage receipt or contract always requires a disposition.
    """
    for root in inventory["roots"]:
        directory = Path(root["path"])
        members = {directory / m["path"]: m for m in root["members"] if m["type"] == "file"}

        def bound(path: Path) -> dict:
            if path not in members:
                raise RootRetirementError(f"required lifecycle authority missing: {path}")
            value, raw = read_json(path, limit=64 * 1024 * 1024)
            if hashlib.sha256(raw).hexdigest() != members[path]["sha256"]:
                raise RootRetirementError(f"changed lifecycle authority: {path}")
            return value

        expected = {p.parent for p in members if p.name in _MARKERS or p.name == _MANIFEST}
        owners = {p.parent for p in members if p.name == "report-owner.json"}
        if any(p.name == "report-ready.json" and p.parent not in owners for p in members):
            raise RootRetirementError("report finalization lacks its original owner")
        finalized = {}
        for owner in owners:
            marker = bound(owner / "report-owner.json")
            request = marker.get("request")
            if (marker.get("schema_version") != "eiel_report_only_run_owner_v1"
                    or marker.get("runtime_root") != str(owner)
                    or not isinstance(request, dict) or request.get("campaign_id") != run_id):
                raise RootRetirementError("report owner identity differs")
            runs = owner / "runs"
            children = {directory / m["path"] for m in root["members"]
                        if (directory / m["path"]).parent == runs and m["type"] == "directory"}
            if not children or any(p.parent == runs for p in members):
                raise RootRetirementError("missing or malformed report owner runs")
            ready = bound(owner / "report-ready.json")
            run = Path(str(ready.get("runtime_root")))
            if (ready.get("schema_version") != "eiel_report_only_finalization_v1"
                    or ready.get("report_sha256") != report_sha256
                    or ready.get("owner_sha256") != canonical_sha256(marker)
                    or marker.get("source", {}).get("commit") != source_commit
                    or children != {run}):
                raise RootRetirementError("finalized report is not bound to this exact execution")
            finalized[run] = ready["manifest_sha256"]
            expected.update(children)
        for base in sorted(expected):
            try:
                manifest = lifecycle.validate_artifact_disposition_manifest_v1(bound(base / _MANIFEST))
                if base in finalized and manifest["manifest_sha256"] != finalized[base]:
                    raise RootRetirementError("finalized disposition changed after report publication")
                # The producer's outer inventory binds the nested manifests.
                # Independently validate each child's own holds and exact rows.
                top = next((p for p in finalized if p == base or p in base.parents), None)
                terminal = top is not None and all(top / m in members for m in _MARKERS)
                if base / "run_passport.json" in members:
                    passport = bound(base / "run_passport.json")
                    ps = passport.pop("passport_sha256", None)
                    if (ps != canonical_sha256(passport) or passport.get("terminal_status") != "completed"
                            or passport.get("run_id") != base.name
                            or passport.get("plan_sha256") != manifest.get("plan_sha256")
                            or passport.get("lifecycle_contract_sha256") != manifest.get("lifecycle_contract_sha256")):
                        raise RootRetirementError(f"run passport differs: {base}")
                if base / "artifact_lifecycle_contract.json" in members:
                    contract = lifecycle.validate_run_artifact_lifecycle_contract_v1(
                        bound(base / "artifact_lifecycle_contract.json")
                    )
                    if contract["contract_sha256"] != manifest.get("lifecycle_contract_sha256"):
                        raise RootRetirementError(f"lifecycle contract differs: {base}")
                    if contract["lifecycle_profile"] != manifest.get("lifecycle_profile"):
                        raise RootRetirementError(f"lifecycle profile differs: {base}")
                    _check_required_releases(contract, manifest)
                else:
                    # For a legacy, non-terminal report with no contract
                    # sidecar, accept only an exactly identified built-in
                    # profile. A custom contract needs its own authority.
                    contract = lifecycle.lifecycle_profile_contract_v1(manifest["lifecycle_profile"])
                    if contract["contract_sha256"] != manifest.get("lifecycle_contract_sha256"):
                        raise RootRetirementError(f"unavailable lifecycle contract: {base}")
                    _check_required_releases(contract, manifest)
                _check_manifest(base, manifest, members, finalized=terminal)
                if base.parent.parent in owners and manifest.get("campaign_id") != run_id:
                    raise RootRetirementError("report campaign differs from disposition")
                if base / _STORAGE in members:
                    storage = bound(base / _STORAGE)
                    digest = storage.pop("receipt_sha256", None)
                    if (digest != canonical_sha256(storage)
                            or storage.get("manifest_sha256") != manifest["manifest_sha256"]
                            or storage.get("run_id") != base.name
                            or not _zero(storage.get("bytes_unresolved_RX"))
                            or storage.get("action_failures")):
                        raise RootRetirementError(f"storage disposition differs: {base}")
            except (lifecycle.ArtifactLifecycleError, TypeError, ValueError, KeyError) as error:
                raise RootRetirementError(f"report disposition refused: {error}") from error
