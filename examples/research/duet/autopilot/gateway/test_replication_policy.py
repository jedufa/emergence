"""Portable owner-policy checks. No real allocations, grants or native worker."""

from types import SimpleNamespace

import pytest

from . import panel, replication, wire
from .test_gateway import NOW, REVISION


def approval():
    return dict(schema=replication.SCHEMA, source_revision=REVISION,
                public_revision="b" * 40, manifest_sha256="c" * 64,
                coverage_sha256="d" * 64, coverage_valid_until=panel.utc(NOW + 900),
                expires_at=panel.utc(NOW + 600))


def test_cover_complete_authorized_window():
    rule = approval()
    policy = dict(replication_reservations={"verified": rule})
    proposal = dict(parent_snapshot_id="verified", budget=dict(max_elapsed_seconds=600))
    service = SimpleNamespace(revision=REVISION)
    assert replication.authorize(service, policy, proposal, NOW) == rule
    with pytest.raises(wire.Error) as failure:
        replication.authorize(service, policy, proposal, NOW + 1)
    assert failure.value.code == "allocation_expiring"
    rule["expires_at"] = panel.utc(NOW + 901)
    assert not replication.active(rule, REVISION, NOW)


@pytest.mark.parametrize("change", ["manifest_sha256", "coverage_sha256", "public_revision"])
def test_renewal_cannot_replace_the_reserved_assignment(change):
    rule = approval()
    policy = dict(replication_reservations={"verified": rule})
    proposal = dict(parent_snapshot_id="verified", design_role="replication")
    plan = dict(proposal=proposal, source_revision=REVISION,
                allocation_id=replication.identity("verified", rule))
    rule["expires_at"] = panel.utc(NOW + 800)
    assert replication.still_approved(plan, policy, NOW, through=NOW + 800)
    rule[change] = "e" * len(rule[change])
    assert not replication.still_approved(plan, policy, NOW)
    assert not replication.still_approved(plan, {}, NOW)


def test_partial_inventory_is_rejected_before_registration(tmp_path):
    path = tmp_path / "inventory.json"
    path.write_bytes(wire.encode(dict(complete=False, admission_authority=False)))
    path.chmod(0o600)
    with pytest.raises(ValueError, match="incomplete private allocation coverage"):
        replication.prepare(path, tmp_path / "design", tmp_path / "registry", tmp_path, panel.utc(NOW))
    assert not (tmp_path / "registry").exists()
