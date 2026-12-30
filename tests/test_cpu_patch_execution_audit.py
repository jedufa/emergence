"""Audit the CPU Patch boundary independently of a workstation extension."""

from types import SimpleNamespace

import pytest
import torch

from engine.campaigns import production_engine_native_bindings as native
from engine.campaigns import production_engine_provider as provider
from engine.campaigns.providers import CampaignProviderError


def _projection(generation):
    return {
        "metadata": {
            "generation": generation,
            "tick": 0,
            "native_runtime_wdl_execution_enable": True,
            "wdl_delayed_hazard_enable": True,
            "configured_steps_per_generation": 4,
        },
        "tensors": {"alive_mask": torch.tensor([True, False])},
    }


def _row(generation):
    return {
        "generation_index": generation,
        "hidden_fallback": False,
        "native_tick_loop_count": 4,
        "wdl_delayed_hazard_enable": 1,
        "wdl_delayed_hazard_tick_count": 4,
        "wdl_delayed_hazard_lethal_exposure_count": 1,
        "wdl_delayed_hazard_damage_total": 1.25,
        "death_rows": 1,
        "alive_count": 1,
        "committed_birth_rows": 1,
        "blocker": "owner parity gate remains open",
    }


def _settle(generation, row, reporting):
    prepared = native.PreparedNativeMechanicsOwnerV1(
        physical_window_arguments=None,
        source_projections=(_projection(generation),),
        cell_ids=("a",),
    )
    result = {
        "checkpoint_projections": (_projection(generation + 1),),
        "terminal_generation": generation + 1,
        "completed_generations": 1,
        "cpu_generation_results": (row,),
    }
    return native._patch_fixed_cpu_project_adapter(
        prepared, direct_result=result, reporting_enabled=reporting,
    ).compact_result_rows


@pytest.mark.parametrize("reporting", [True, False])
def test_wdl_prefix_survives_resumed_cpu_projection(reporting):
    first = _settle(0, _row(0), reporting)
    second = _settle(1, _row(1), reporting)
    (merged,) = native._merge_native_cell_metric_snapshots_v1(first, second)
    assert merged["metrics"]["wdl.lethal_exposure_total"] == 2
    assert merged["metrics"]["wdl.damage_total"] == 2.5
    assert merged["owner_blockers"] == ["owner parity gate remains open"]
    if reporting:
        assert [row["wdl"]["damage_total"] for row in merged["generation_metrics"]] == [1.25, 1.25]


@pytest.mark.parametrize("name,value", [
    ("wdl_delayed_hazard_lethal_exposure_count", None),
    ("wdl_delayed_hazard_lethal_exposure_count", True),
    ("wdl_delayed_hazard_damage_total", float("nan")),
    ("wdl_delayed_hazard_damage_total", -1.0),
    ("wdl_delayed_hazard_damage_total", "1.25"),
    ("wdl_delayed_hazard_tick_count", 3),
    ("native_tick_loop_count", 3),
    ("wdl_delayed_hazard_enable", 0),
    ("generation_index", 2),
])
def test_invalid_cpu_evidence_cannot_become_zero_or_valid(name, value):
    row = _row(0)
    if value is None:
        del row[name]
    else:
        row[name] = value
    with pytest.raises(CampaignProviderError):
        _settle(0, row, True)


def test_cpu_owner_mask_selects_only_requested_mechanics():
    runner = SimpleNamespace(env_cfg=SimpleNamespace(wdl_delayed_hazard_enable=True))
    mask = native._cpu_capability_mask_for_runner_v1(runner)
    assert mask["wdl"] and mask["wdl_storage"] and not mask.get("jungle")
    runner.env_cfg = SimpleNamespace(jungle_reproduction_emissions_enable=True)
    mask = native._cpu_capability_mask_for_runner_v1(runner)
    assert mask["jungle"] and not mask.get("wdl")


@pytest.mark.parametrize("binding_id", [
    native.WDL_JUNGLE_FIXED_MLP_BINDING_ID, native.WDL_JUNGLE_EED_FIXED_MLP_BINDING_ID
])
def test_cpu_profile_rejects_unimplemented_v2_before_loading_artifacts(monkeypatch, binding_id):
    execution = provider.EielProductionExecutionProviderV1(
        device="cpu", profile_id=provider.CPU_PROFILE_ID
    )
    monkeypatch.setattr(provider, "production_engine_configuration_v1", lambda _: SimpleNamespace())
    monkeypatch.setattr(execution, "_direct_resident_binding", lambda _: SimpleNamespace(binding_id=binding_id))
    reasons = execution._patch_fixed_readiness_reasons({}, SimpleNamespace())
    assert len(reasons) == 1
    assert "Genome V2" in str(reasons[0])
    with pytest.raises(CampaignProviderError, match="Genome V2"):
        execution._resolved_execution_adapters({})


def test_valid_wdl_calls_integrated_patch_owner_once_per_generation():
    calls = []

    class Owner:
        def execute_generation_patch_with_population_birth_commit_cpu(self, generation, ticks, cap):
            calls.append((generation, ticks, cap))
            return _row(generation)

        def export_checkpoint_projection(self):
            return _projection(4)

    prepared = SimpleNamespace(
        owners=(Owner(),), initial_generation=2, ticks_per_generation=4,
        source_projections=(_projection(2),), ordinary_births_enabled=True,
        max_births_per_generation=3, generation_turnover_enabled=False, population_size=2,
    )
    native._patch_fixed_cpu_execute_adapter(
        None, physical_window_arguments=prepared, logical_generation_count=2
    )
    assert calls == [(2, 4, 3), (3, 4, 3)]


def test_old_incomplete_cpu_prefix_cannot_be_merged_as_zero():
    first = _settle(0, _row(0), True)
    del first[0]["generation_metrics"][0]["wdl"]
    with pytest.raises(CampaignProviderError, match="generation evidence"):
        native._merge_native_cell_metric_snapshots_v1(first, _settle(1, _row(1), True))


@pytest.mark.parametrize("unsupported", [
    "reproduce_requires_mate", "genome_upgrade_v2_enable", "native_runtime_eed_execution_enable",
])
def test_unsupported_patch_execution_stops_before_first_tick(unsupported):
    source = _projection(0)
    source["metadata"][unsupported] = True
    prepared = SimpleNamespace(owners=(object(),), source_projections=(source,))
    with pytest.raises(CampaignProviderError, match="Genome V2"):
        native._patch_fixed_cpu_execute_adapter(
            None, physical_window_arguments=prepared, logical_generation_count=1
        )


def test_permuted_grid_uses_biological_ids_only_between_native_boundaries():
    import numpy as np
    from engine.perf.cxxbackbone10_resident_state_owner import (
        _native_agent_id_grid, _reference_agent_slot_grid,
    )

    slots = np.array([1, 0, 90001, -1], dtype=np.int64)
    ys = np.array([0, 1, 0, -1], dtype=np.int32)
    xs = np.array([0, 1, 2, -1], dtype=np.int32)
    locations = np.array([[0, -1, 2], [-1, 1, -1]], dtype=np.int32)
    env = SimpleNamespace(
        slot_to_agent_id=slots,
        agent_grid=locations.copy(),
        agent_world_alive_by_slot=slots >= 0,
    )
    native_grid = _native_agent_id_grid(env)
    np.testing.assert_array_equal(native_grid, [[1, -1, 90001], [-1, 0, -1]])
    np.testing.assert_array_equal(env.agent_grid, locations)
    restored = _reference_agent_slot_grid(native_grid, slots, ys, xs)
    np.testing.assert_array_equal(restored, locations)
    # A legacy grid may contain slots that are also valid, different IDs.
    old_grid = locations.copy()
    old_grid[0, 2] = 90001
    with pytest.raises(RuntimeError, match="legacy slot handles"):
        _reference_agent_slot_grid(old_grid, slots, ys, xs)
    slots[2] = -1
    with pytest.raises(RuntimeError, match="representable agent ID"):
        _native_agent_id_grid(env)
    slots[2] = 2**31
    with pytest.raises(RuntimeError, match="representable agent ID"):
        _native_agent_id_grid(env)


def test_public_wdl_probe_totals_match_native_summary_with_authoritative_fields():
    # A04's historical stub used ad-hoc aliases and lacked tick evidence.
    legacy = _row(0)
    del legacy["wdl_delayed_hazard_lethal_exposure_count"]
    del legacy["wdl_delayed_hazard_damage_total"]
    legacy.update(wdl_lethal_exposure_count=7, wdl_damage_total=12.5)
    with pytest.raises(CampaignProviderError):
        _settle(0, legacy, True)

    row = _row(0)
    row["wdl_delayed_hazard_lethal_exposure_count"] = 7
    row["wdl_delayed_hazard_damage_total"] = 12.5
    cpu, = _settle(0, row, True)
    columns = native._GENERATION_SUMMARY_COLUMNS_V1
    wdl_columns = native._WDL_GENERATION_METRIC_NAMES_V2
    summary = torch.zeros((1, 1, len(columns)), dtype=torch.float64)
    for key in ("alive_after_turnover", "births", "deaths"):
        summary[0, 0, columns.index(key)] = 1.0
    wdl = torch.zeros((1, 1, len(wdl_columns)), dtype=torch.float64)
    wdl[0, 0, wdl_columns.index("lethal_exposure_count")] = 7
    wdl[0, 0, wdl_columns.index("damage_total")] = 12.5
    projected, = native._project_native_cell_metrics_v1(
        (_projection(1),), cell_ids=("a",),
        direct_result={"generation_summary_scalar": summary, "completed_generations": 1},
        wdl_generation_metrics=wdl,
    )
    for key, expected in (("wdl.lethal_exposure_total", 7), ("wdl.damage_total", 12.5)):
        assert cpu["metrics"][key] == projected["metrics"][key] == expected


@pytest.mark.parametrize("reporting", [True, False])
@pytest.mark.parametrize("failure", ["gap", "duplicate", "missing", "interval", "negative", "nan", "bool", "count"])
def test_wdl_snapshot_prefix_requires_complete_contiguous_evidence(reporting, failure):
    first = _settle(0, _row(0), reporting)
    generation = {"gap": 2, "duplicate": 0}.get(failure, 1)
    second = _settle(generation, _row(generation), reporting)
    if failure == "missing":
        first[0].pop("wdl_tick_count", None)
    if failure == "interval":
        first[0]["wdl_ticks_per_generation"] = 3
    if failure == "negative":
        first[0]["metrics"]["wdl.damage_total"] = -0.5
    if failure == "nan":
        first[0]["metrics"]["wdl.damage_total"] = float("nan")
    if failure == "bool":
        first[0]["metrics"]["wdl.lethal_exposure_total"] = True
    if failure == "count":
        del first[0]["metrics"]["wdl.lethal_exposure_total"]
    with pytest.raises(CampaignProviderError):
        native._merge_native_cell_metric_snapshots_v1(first, second)


@pytest.mark.parametrize("value", [0.0, False, float("nan")])
def test_wdl_generation_rows_must_match_their_summary(value):
    first = _settle(0, _row(0), True)
    first[0]["generation_metrics"][0]["wdl"]["damage_total"] = value
    with pytest.raises(CampaignProviderError):
        native._merge_native_cell_metric_snapshots_v1(first, _settle(1, _row(1), True))


def test_wdl_prefix_survives_switch_to_compact_without_recounting():
    first = _settle(0, _row(0), True)
    compact = native._merge_native_cell_metric_snapshots_v1(first, _settle(1, _row(1), False))
    merged, = native._merge_native_cell_metric_snapshots_v1(compact, _settle(2, _row(2), False))
    assert "generation_metrics" not in merged
    assert merged["wdl_tick_count"] == 12
    assert merged["wdl_ticks_per_generation"] == 4
    assert merged["metrics"]["wdl.damage_total"] == 3.75
