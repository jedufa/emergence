from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

import pytest

from emergence_contracts import (
    SCIENCE_STRATEGY_ATTRIBUTION_CAPABILITIES_V1,
    SCIENCE_STRATEGY_ATTRIBUTION_DENOMINATOR_FIELDS_V1,
    SCIENCE_STRATEGY_ATTRIBUTION_EVENT_KINDS_V1,
    SCIENCE_STRATEGY_ATTRIBUTION_SCHEMA_V1,
    strategy_attribution_configuration_v1,
    validate_strategy_attribution_configuration_v1,
)
from engine.perf.cuda_full_evolution_v2.science_native_world_runtime_v1 import (
    founder_profile_policy_bindings_v1,
)
from emergence_evidence.science_strategy_attribution_v1 import (
    _Agent,
    _StreamingAgent,
    _StreamingWorldState,
    _classify_worlds,
    _offspring_survival,
    _population_survival,
    _stream_add_terminal_metrics,
    _sum_metrics,
    COMPACT_SCIENCE_AGENT_METRIC_FIELDS_V1,
    _stream_add_offspring_survival,
    classify_causal_class_v1,
    strategy_group_id_v1,
    strategy_union_v1,
)


def _binding() -> dict[str, object]:
    return {
        "schema_version": SCIENCE_STRATEGY_ATTRIBUTION_SCHEMA_V1,
        "event_kinds": list(SCIENCE_STRATEGY_ATTRIBUTION_EVENT_KINDS_V1),
        "identity_mode": "declared_policy_mapping_v1",
        "lineage_mode": "parent_ancestry_v1",
        "strategy_ids": ["alpha", "beta"],
        "policy_id_to_strategy_id": {
            "sha256:" + "a" * 64: "alpha",
            "sha256:" + "b" * 64: "beta",
        },
        "denominator_fields": list(SCIENCE_STRATEGY_ATTRIBUTION_DENOMINATOR_FIELDS_V1),
    }


def test_explicit_binding_is_valid_only_with_all_generic_observation_tokens() -> None:
    configuration = {"strategy_attribution": _binding()}
    required = list(SCIENCE_STRATEGY_ATTRIBUTION_CAPABILITIES_V1)
    assert strategy_attribution_configuration_v1(configuration) == _binding()
    assert validate_strategy_attribution_configuration_v1(
        configuration, required_observations=required
    ) == ()

    for omitted in SCIENCE_STRATEGY_ATTRIBUTION_CAPABILITIES_V1:
        reduced = [token for token in required if token != omitted]
        errors = validate_strategy_attribution_configuration_v1(
            configuration, required_observations=reduced
        )
        assert f"required_observations:{omitted}" in errors


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("event_kinds", ["birth"]),
        ("identity_mode", "unknown_identity_mode_v1"),
        ("lineage_mode", "founder_only_v1"),
        ("denominator_fields", ["birth_attempt_count"]),
        ("policy_id_to_strategy_id", {}),
    ],
)
def test_binding_rejects_incomplete_or_ambiguous_join_contract(
    field: str, value: object
) -> None:
    binding = _binding()
    binding[field] = value
    errors = validate_strategy_attribution_configuration_v1(
        {"strategy_attribution": binding},
        required_observations=list(SCIENCE_STRATEGY_ATTRIBUTION_CAPABILITIES_V1),
    )
    assert any(field in error for error in errors)


def test_unconfigured_reducers_remain_backward_compatible() -> None:
    assert strategy_attribution_configuration_v1({"ordinary": True}) is None
    assert validate_strategy_attribution_configuration_v1(
        {"ordinary": True}, required_observations=[]
    ) == ()


def test_policy_bindings_are_derived_from_reusable_founder_registry() -> None:
    bindings = founder_profile_policy_bindings_v1(
        (
            "native-neutral-v1",
            "native-resource-specialist-v1",
            "native-movement-specialist-v1",
            "native-risk-resistant-v1",
        )
    )
    assert set(bindings.values()) == {
        "native-neutral-v1",
        "native-resource-specialist-v1",
        "native-movement-specialist-v1",
        "native-risk-resistant-v1",
    }
    assert all(key.startswith("sha256:") and len(key) == 71 for key in bindings)


def test_required_observation_type_is_fail_closed() -> None:
    configuration = {"strategy_attribution": _binding()}
    errors = validate_strategy_attribution_configuration_v1(
        configuration, required_observations={"not": "a token list"}
    )
    assert "required_observations.type" in errors


def _result(
    *,
    active_count: int,
    births: int,
    eligible: int,
    first_birth: int | None = None,
    first_death: int | None = None,
    extinction: int | None = None,
    pressure_onset: int | None = None,
    mixed: bool = False,
) -> dict:
    return {
        "time_to_first_birth": {"absolute_tick": first_birth},
        "time_to_first_death": {"absolute_tick": first_death},
        "extinction": {"absolute_tick": extinction},
        "survival_curve": [{"absolute_tick": 10_000, "active_count": active_count}],
        "event_counts": {"birth": births, "death": 0},
        "reproduction_funnel": {
            "all_agents": {
                "reproduction_eligible_count": eligible,
                "mate_candidate_count": eligible,
                "birth_attempt_count": births,
            }
        },
        "initial_composition": {"mixed": mixed},
        "pressure_exposure": {"onset_absolute_tick": pressure_onset},
    }


def test_strategy_union_is_deterministic_and_preserves_mixed_identity() -> None:
    assert strategy_union_v1(("z", "a"), ("a",)) == ("a", "z")
    assert strategy_group_id_v1(("z", "a")) == "a+z"


def test_streaming_persistence_keeps_founders_and_excludes_them_from_offspring_denominator() -> None:
    state = SimpleNamespace(
        population_offspring={},
        persistence_to_early=defaultdict(int),
        offspring_survived=defaultdict(lambda: defaultdict(int)),
    )
    founder = _StreamingAgent(("alpha",), birth_tick=0, lineage_depth=0, founder=True)
    child = _StreamingAgent(("alpha", "beta"), birth_tick=2, lineage_depth=1)

    _stream_add_offspring_survival(
        state, founder, death_tick=None, thresholds=(10,), early_life_tick=10
    )
    _stream_add_offspring_survival(
        state, child, death_tick=None, thresholds=(10,), early_life_tick=10
    )

    assert dict(state.persistence_to_early) == {"alpha": 2, "beta": 1}
    assert dict(state.offspring_survived["alpha"]) == {"10": 1}
    assert dict(state.offspring_survived["beta"]) == {"10": 1}


def test_causal_classification_a_baseline_death() -> None:
    row = _result(active_count=0, births=0, eligible=0, first_death=4, extinction=4)
    assert classify_causal_class_v1(row)["class"] == "UNRESOLVED"
    row["causal_evidence"] = {"founder_death_cause": "age"}
    assert classify_causal_class_v1(row)["class"] == "UNRESOLVED"
    row["causal_evidence"]["founder_death_cause"] = "energy"
    assert classify_causal_class_v1(row)["class"] == "A"


def test_causal_classification_b_survives_without_reproduction_opportunity() -> None:
    result = classify_causal_class_v1(_result(active_count=256, births=0, eligible=0))
    assert result["class"] == "B"


def test_causal_classification_c_births_but_no_early_persistence() -> None:
    result = classify_causal_class_v1(
        _result(active_count=0, births=3, eligible=4, first_birth=2, extinction=30)
    )
    assert result["class"] == "C"


def test_causal_classification_d_pressure_contrast() -> None:
    result = classify_causal_class_v1(
        _result(
            active_count=0,
            births=3,
            eligible=4,
            first_birth=2,
            extinction=2_000,
            pressure_onset=1_000,
        ),
        pressure_control_survives=True,
    )
    assert result["class"] == "D"


def test_causal_classification_e_mixed_persistence() -> None:
    row = _result(active_count=12, births=3, eligible=4, mixed=True)
    assert classify_causal_class_v1(row)["class"] == "UNRESOLVED"
    row["survival_curve"][0]["active_by_current_strategy"] = {"a": 6, "b": 6}
    row["reproduction_funnel"]["parent_birth_events_by_current_strategy"] = {"a": 3, "b": 3}
    row["causal_evidence"] = {"directional_contrast": "no_directional_difference"}
    assert classify_causal_class_v1(row)["class"] == "E"
    row["survival_curve"][0]["active_count"] = 1
    assert classify_causal_class_v1(row)["class"] == "UNRESOLVED"

def test_unique_censuses_and_lifetime_totals_agree_across_python_reducers() -> None:
    metrics = dict.fromkeys(COMPACT_SCIENCE_AGENT_METRIC_FIELDS_V1, 3)
    records = [
        _Agent(("a", "b"), 500, 1, alive=False, death_tick=600, death_metrics=metrics),
        _Agent(("b",), 550, 2, latest_metrics=metrics),
    ]
    reference = SimpleNamespace(agents=dict(enumerate(records)), births=2)
    result = _offspring_survival(reference, terminal=650, early_life_tick=600)
    survival = result["all_offspring"]
    assert survival["alive_at_tick"] == {"100": 0, "250": 0, "500": 1, "600": 1, "650": 1}
    assert survival["survived_to_age"]["100"] == 1
    assert survival["censored_before_age"]["250"] == 1
    assert result["by_strategy"]["a"]["survived_to"] == {"500": 1}
    totals, counts, all_agents = _sum_metrics(reference)
    assert counts == {"a": 1, "b": 2}
    assert all_agents == totals["b"]
    stream = _StreamingWorldState(world=None, contract={}, start_tick=0)
    ticks = result["threshold_ticks"]
    for row in records:
        agent = _StreamingAgent(row.strategy_ids, row.birth_tick, row.lineage_depth)
        _stream_add_terminal_metrics(stream, agent, metrics)
        _stream_add_offspring_survival(
            stream, agent, death_tick=row.death_tick, thresholds=ticks, early_life_tick=600
        )
    assert stream.population_totals == all_agents
    assert _population_survival(ticks, stream.population_offspring, 2) == survival
    assert stream.offspring_survived["a"] == {"500": 1}


def test_pressure_comparison_needs_unique_control_at_matching_terminal_horizon() -> None:
    exposed = _result(
        active_count=2, births=1, eligible=1, first_birth=100,
        extinction=12000, pressure_onset=5000,
    )
    control = _result(active_count=2, births=1, eligible=1, first_birth=100)
    for row, regime in [(exposed, "early"), (control, "off")]:
        row["dimension_bindings"] = {"pressure_regime": regime, "seed": 42}
        row["integrity"] = {"terminal_next_absolute_tick": 25000}
        row["survival_curve"].append({"absolute_tick": 25000, "active_count": 0})

    def paired(*controls):
        _classify_worlds([exposed, *controls], early_life_tick=10000, pressure_factor="pressure_regime")
        return exposed["causal_classification"]["class"]

    assert paired(control) == "UNRESOLVED"
    control["survival_curve"][-1]["active_count"] = 1
    assert paired(control) == "D"
    assert paired(control, control.copy()) == "UNRESOLVED"
    control["integrity"]["terminal_next_absolute_tick"] = 26000
    assert paired(control) == "UNRESOLVED"
