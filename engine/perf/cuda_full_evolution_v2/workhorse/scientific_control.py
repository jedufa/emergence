"""Versioned branch-local scientific controls for Workhorse V2.

Selected-world checkpoints and indexed-continuation receipts bind these
controls. Transition revision 5 rounds delayed costs and fractional resource
growth stochastically on the ordinary path, including V1 controls. A V2 mask
selects exactly its named effects. Omission of either rounding law is an
explicit floor-rounding ablation. To add copy and bit variation to mutation
while retaining both rounding laws, use::

    --research-effects mutation_target delayed_charge fractional_growth
    --mutation-rate 0.125 --resource-multiplier 0.00390625

Use one or more names to isolate effects. For a food calibration pair use the
same checkpoint and flags with multipliers 1 and 1/256 (0.00390625). The latter
is an experimental setting. Check empty gathers after initial stores deplete
and compare the change in delayed damage units with raw exposure. Replaying a
V2 branch requires retaining its effects mask or explicitly choosing another
V2 arm. Historical checkpoint identities require the corresponding earlier build.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from .contract import (
    WORKHORSE_SEMANTIC_TRANSITION_SHA256_V2,
    WORKHORSE_TIME_AUTHORITY_V2,
    canonical_sha256,
)


WORKHORSE_SCIENTIFIC_CONTROL_CONTRACT_SCHEMA_V1: Final[str] = (
    "eiel_workhorse_scientific_control_contract_v1"
)
WORKHORSE_ACTIVE_SCIENTIFIC_CONTROL_STATE_SCHEMA_V1: Final[str] = (
    "eiel_workhorse_active_scientific_control_state_v1"
)
WORKHORSE_SCIENTIFIC_CONTROL_APPLICATION_SCHEMA_V2: Final[str] = (
    "eiel_workhorse_scientific_control_application_v2"
)
WORKHORSE_SCIENTIFIC_CONTROL_APPLICATION_SCHEMA_V1: Final[str] = (
    "eiel_workhorse_scientific_control_application_v1"
)
WORKHORSE_SCIENTIFIC_CONTROL_NATIVE_ABI_V1: Final[str] = (
    "eiel_workhorse_scientific_control_native_abi_v1"
)
WORKHORSE_SCIENTIFIC_CONTROL_NATIVE_EXPORTS_V1: Final[tuple[str, ...]] = (
    "apply_science_controls_v1",
    "science_control_abi_version_v1",
    "science_controls_readback_v1",
)
WORKHORSE_SCIENTIFIC_CONTROL_IDS_V1: Final[frozenset[str]] = frozenset(
    {"environment.resource.multiplier", "mutation.rate"}
)


class WorkhorseScientificControlError(ValueError):
    """A scientific control cannot be represented by the closed native ABI."""


def _native_mapping_v1(
    *, resource_multiplier: float, mutation_rate: float
) -> dict[str, Any]:
    if (
        type(resource_multiplier) not in {int, float}
        or not 0.0 <= resource_multiplier <= 16.0
    ):
        raise WorkhorseScientificControlError(
            "resource multiplier must be finite in [0,16]"
        )
    if (
        type(mutation_rate) not in {int, float}
        or not 0.0 <= mutation_rate <= 1.0
    ):
        raise WorkhorseScientificControlError(
            "mutation rate must be finite in [0,1]"
        )
    words = []
    for field, value in (("mutation rate", mutation_rate), ("resource multiplier", resource_multiplier)):
        quantized = int(round(value * 65536.0))
        if value > 0 and quantized == 0:
            raise WorkhorseScientificControlError(f"{field} rounds to zero in Q16")
        words.append(quantized)
    return {
        "schema_version": "eiel_workhorse_scientific_control_native_mapping_v1",
        "base_transition_sha256": WORKHORSE_SEMANTIC_TRANSITION_SHA256_V2,
        "ordered_fields": [
            "mutation_threshold_u16",
            "resource_multiplier_q16",
        ],
        "ordered_values": words,
        "default_preservation": {
            "mutation_threshold_u16": 8192,
            "resource_multiplier_q16": 65536,
            "default_control_path_is_byte_identical": False,
        },
        "runtime_abi": {
            "abi_id": WORKHORSE_SCIENTIFIC_CONTROL_NATIVE_ABI_V1,
            "required_exports": list(WORKHORSE_SCIENTIFIC_CONTROL_NATIVE_EXPORTS_V1),
            "application_rule": "FRESH_RESTORED_OWNER_AT_BOUND_BRANCH_TICK_ONCE",
        },
    }


def workhorse_scientific_control_contract_v1(
    *,
    effective_next_absolute_tick: int,
    resource_multiplier: float,
    mutation_rate: float,
) -> dict[str, Any]:
    """Seal the two V1 branch-local controls and their exact native mapping."""

    if type(effective_next_absolute_tick) is not int or effective_next_absolute_tick < 0:
        raise WorkhorseScientificControlError(
            "scientific controls require a nonnegative absolute branch tick"
        )
    native = _native_mapping_v1(
        resource_multiplier=resource_multiplier, mutation_rate=mutation_rate
    )
    controls = {
        "environment.resource.multiplier": float(resource_multiplier),
        "mutation.rate": float(mutation_rate),
    }
    body = {
        "schema_version": WORKHORSE_SCIENTIFIC_CONTROL_CONTRACT_SCHEMA_V1,
        "time_authority": WORKHORSE_TIME_AUTHORITY_V2,
        "effective_next_absolute_tick": effective_next_absolute_tick,
        "controls": controls,
        "native_mapping": native,
        "unsupported_control_policy": "FAIL_CLOSED",
    }
    return {**body, "control_contract_sha256": canonical_sha256(body)}


def validate_workhorse_scientific_control_contract_v1(
    value: Mapping[str, Any],
) -> dict[str, Any]:
    fields = {
        "schema_version",
        "time_authority",
        "effective_next_absolute_tick",
        "controls",
        "native_mapping",
        "unsupported_control_policy",
        "control_contract_sha256",
    }
    if type(value) is not dict or set(value) != fields:
        raise WorkhorseScientificControlError(
            "scientific control contract fields are inexact"
        )
    controls = value.get("controls")
    if type(controls) is not dict or set(controls) != WORKHORSE_SCIENTIFIC_CONTROL_IDS_V1:
        raise WorkhorseScientificControlError(
            "scientific control contract contains unsupported controls"
        )
    expected = workhorse_scientific_control_contract_v1(
        effective_next_absolute_tick=value.get("effective_next_absolute_tick"),
        resource_multiplier=controls["environment.resource.multiplier"],
        mutation_rate=controls["mutation.rate"],
    )
    if dict(value) != expected:
        raise WorkhorseScientificControlError(
            "scientific control contract does not recompute"
        )
    return expected


def workhorse_active_scientific_control_state_v1(
    *,
    captured_next_absolute_tick: int,
    resource_multiplier: float,
    mutation_rate: float,
) -> dict[str, Any]:
    """Seal the active values for selected-world checkpoint metadata."""

    if type(captured_next_absolute_tick) is not int or captured_next_absolute_tick < 0:
        raise WorkhorseScientificControlError(
            "active controls require a nonnegative captured absolute tick"
        )
    native = _native_mapping_v1(
        resource_multiplier=resource_multiplier, mutation_rate=mutation_rate
    )
    controls = {
        "environment.resource.multiplier": float(resource_multiplier),
        "mutation.rate": float(mutation_rate),
    }
    body = {
        "schema_version": WORKHORSE_ACTIVE_SCIENTIFIC_CONTROL_STATE_SCHEMA_V1,
        "time_authority": WORKHORSE_TIME_AUTHORITY_V2,
        "captured_next_absolute_tick": captured_next_absolute_tick,
        "controls": controls,
        "native_mapping": native,
    }
    return {**body, "active_control_state_sha256": canonical_sha256(body)}


def validate_workhorse_active_scientific_control_state_v1(
    value: Mapping[str, Any],
) -> dict[str, Any]:
    if type(value) is not dict or set(value) != {
        "schema_version",
        "time_authority",
        "captured_next_absolute_tick",
        "controls",
        "native_mapping",
        "active_control_state_sha256",
    }:
        raise WorkhorseScientificControlError(
            "active scientific control state fields are inexact"
        )
    controls = value.get("controls")
    if type(controls) is not dict or set(controls) != WORKHORSE_SCIENTIFIC_CONTROL_IDS_V1:
        raise WorkhorseScientificControlError(
            "active scientific control state contains unsupported controls"
        )
    expected = workhorse_active_scientific_control_state_v1(
        captured_next_absolute_tick=value.get("captured_next_absolute_tick"),
        resource_multiplier=controls["environment.resource.multiplier"],
        mutation_rate=controls["mutation.rate"],
    )
    if dict(value) != expected:
        raise WorkhorseScientificControlError(
            "active scientific control state does not recompute"
        )
    return expected


WORKHORSE_SCIENTIFIC_CONTROL_CONTRACT_SCHEMA_V2: Final = (
    "eiel_workhorse_scientific_control_contract_v2"
)
WORKHORSE_ACTIVE_SCIENTIFIC_CONTROL_STATE_SCHEMA_V2: Final = (
    "eiel_workhorse_active_scientific_control_state_v2"
)
WORKHORSE_SCIENTIFIC_CONTROL_NATIVE_EXPORTS_V2: Final = (
    "apply_science_controls_v2",
    "science_control_abi_version_v2",
    "science_controls_readback_v2",
)
WORKHORSE_EFFECTS_V2: Final = {
    "mutation_target": 1,
    "delayed_charge": 2,
    "fractional_growth": 4,
}


def workhorse_scientific_control_contract_v2(
    *,
    effective_next_absolute_tick: int,
    resource_multiplier: float,
    mutation_rate: float,
    effects_mask: int,
) -> dict[str, Any]:
    """Bind the chosen corrections to a specific continuation and source tick."""
    if type(effects_mask) is not int or not 1 <= effects_mask <= 7:
        raise WorkhorseScientificControlError("effects mask must be an integer in [1,7]")
    body = workhorse_scientific_control_contract_v1(
        effective_next_absolute_tick=effective_next_absolute_tick,
        resource_multiplier=resource_multiplier,
        mutation_rate=mutation_rate,
    )
    del body["control_contract_sha256"]
    body["schema_version"] = WORKHORSE_SCIENTIFIC_CONTROL_CONTRACT_SCHEMA_V2
    body["controls"]["effects_mask"] = effects_mask
    native = body["native_mapping"]
    del native["default_preservation"]
    native["schema_version"] = "eiel_workhorse_scientific_control_native_mapping_v2"
    native["ordered_fields"].append("effects_mask")
    native["ordered_values"].append(effects_mask)
    native["runtime_abi"].update(
        abi_id="eiel_workhorse_scientific_control_native_abi_v2",
        required_exports=list(WORKHORSE_SCIENTIFIC_CONTROL_NATIVE_EXPORTS_V2),
    )
    native["transition_overrides"] = {
        "base_transition_sha256": WORKHORSE_SEMANTIC_TRANSITION_SHA256_V2,
        "flags": dict(WORKHORSE_EFFECTS_V2),
        "omitted_effects": "floor rounding or fixed copy A and bit 7",
        "mutation_target": "domain 0x44 by child ID, bits 0..4 locus, 5 copy, 6..8 bit",
        "delayed_charge": "stochastic round active/8 using domain 0x46 by site",
        "fractional_growth": "stochastic round growth*multiplier using domain 0x45 by site",
        "rounding": "floor plus one when low 16 bits are below Q16 remainder",
    }
    return {**body, "control_contract_sha256": canonical_sha256(body)}


def workhorse_active_scientific_control_state_v2(
    *,
    captured_next_absolute_tick: int,
    resource_multiplier: float,
    mutation_rate: float,
    effects_mask: int,
) -> dict[str, Any]:
    body = workhorse_scientific_control_contract_v2(
        effective_next_absolute_tick=captured_next_absolute_tick,
        resource_multiplier=resource_multiplier,
        mutation_rate=mutation_rate,
        effects_mask=effects_mask,
    )
    del body["effective_next_absolute_tick"], body["control_contract_sha256"]
    body["captured_next_absolute_tick"] = captured_next_absolute_tick
    body["schema_version"] = WORKHORSE_ACTIVE_SCIENTIFIC_CONTROL_STATE_SCHEMA_V2
    return {**body, "active_control_state_sha256": canonical_sha256(body)}


def validate_workhorse_control(value: Mapping[str, Any], *, captured: bool) -> dict[str, Any]:
    """Accept an exact old or new envelope without weakening the V1 validators."""
    if type(value) is not dict:
        raise WorkhorseScientificControlError("scientific controls must be a mapping")
    schema = (
        WORKHORSE_ACTIVE_SCIENTIFIC_CONTROL_STATE_SCHEMA_V2
        if captured else WORKHORSE_SCIENTIFIC_CONTROL_CONTRACT_SCHEMA_V2
    )
    if value.get("schema_version") != schema:
        if captured:
            return validate_workhorse_active_scientific_control_state_v1(value)
        return validate_workhorse_scientific_control_contract_v1(value)
    controls = value.get("controls")
    if type(controls) is not dict or set(controls) != (
        WORKHORSE_SCIENTIFIC_CONTROL_IDS_V1 | {"effects_mask"}
    ):
        raise WorkhorseScientificControlError("V2 controls are incomplete or unsupported")
    kwargs = dict(
        resource_multiplier=controls["environment.resource.multiplier"],
        mutation_rate=controls["mutation.rate"],
        effects_mask=controls["effects_mask"],
    )
    expected = (
        workhorse_active_scientific_control_state_v2(
            captured_next_absolute_tick=value.get("captured_next_absolute_tick"),
            **kwargs,
        )
        if captured else workhorse_scientific_control_contract_v2(
            effective_next_absolute_tick=value.get("effective_next_absolute_tick"),
            **kwargs,
        )
    )
    if value != expected or canonical_sha256(value) != canonical_sha256(expected):
        raise WorkhorseScientificControlError("V2 controls do not recompute")
    return expected


__all__ = (
    "WORKHORSE_ACTIVE_SCIENTIFIC_CONTROL_STATE_SCHEMA_V2",
    "WORKHORSE_SCIENTIFIC_CONTROL_CONTRACT_SCHEMA_V2",
    "WORKHORSE_SCIENTIFIC_CONTROL_NATIVE_EXPORTS_V2",
    "WORKHORSE_EFFECTS_V2",
    "validate_workhorse_control",
    "workhorse_active_scientific_control_state_v2",
    "workhorse_scientific_control_contract_v2",
    "WORKHORSE_ACTIVE_SCIENTIFIC_CONTROL_STATE_SCHEMA_V1",
    "WORKHORSE_SCIENTIFIC_CONTROL_APPLICATION_SCHEMA_V1",
    "WORKHORSE_SCIENTIFIC_CONTROL_APPLICATION_SCHEMA_V2",
    "WORKHORSE_SCIENTIFIC_CONTROL_CONTRACT_SCHEMA_V1",
    "WORKHORSE_SCIENTIFIC_CONTROL_IDS_V1",
    "WORKHORSE_SCIENTIFIC_CONTROL_NATIVE_ABI_V1",
    "WORKHORSE_SCIENTIFIC_CONTROL_NATIVE_EXPORTS_V1",
    "WorkhorseScientificControlError",
    "validate_workhorse_active_scientific_control_state_v1",
    "validate_workhorse_scientific_control_contract_v1",
    "workhorse_active_scientific_control_state_v1",
    "workhorse_scientific_control_contract_v1",
)
