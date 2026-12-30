"""Measure newborns before a survival filter can remove them from the sample."""
from types import SimpleNamespace
import pytest

from simulation.metrics_pkg import structural_selection_funnel as selection
from simulation.metrics_pkg import structural_tick_reproduction_funnel as tick


def _runner():
    cfg = SimpleNamespace(
        structural_tick_reproduction_funnel_reporting_enable=True,
        structural_selection_funnel_reporting_enable=True,
    )
    return SimpleNamespace(sim_cfg=cfg, inspect_developmental_expression=lambda a: {})


def _event(cid):
    def live(aid):
        return dict(agent_id=aid, observed=True, live_effect_present=True,
                    effect_signature="example", live_graph_valid=True)
    return dict(event_type="birth_success", parent_id=0, mate_id=-1, child_id=cid,
                structural_parent=live(0), structural_child=live(cid))


def test_dead_and_unobserved_newborns_have_different_evidence(tmp_path):
    runner = _runner()
    events = [_event(i) for i in range(1, 521)]
    agents = [SimpleNamespace(agent_id=1)]
    # Only the first child survives. Its later expression has also changed.
    end = tick.write_generation(
        runner=runner, run_dir=str(tmp_path), generation=0, alive_after_agents=agents,
        birth_contexts=events, post_refill_agents=[],
    )
    pre = dict(birth_contexts=events, alive_end=[{"agent_id": 1}])
    selected = selection.write_generation(
        runner=runner, run_dir=str(tmp_path), generation=0, pre_turnover_snapshot=pre,
        post_refill_agents=agents, turnover_snapshot={},
    )
    for result in (end, selected):
        assert len(result["child_links"]) == result["child_live_effect_present_count"] == 520
        rows = {r["stage"]: r for r in result["stage_summary"]}
        assert rows["child_inheritance"]["live_effect_fraction"] == 1
        parent = "successful_reproducer" if result is selected else "successful_tick_reproducer"
        assert rows[parent]["agent_count"] == rows[parent]["live_effect_present_count"] == 1
        assert result["behavior_rates"]["chosen_action_rate_per_decision"] is None
    assert end["child_links"][0]["child_alive_post_refill"] == 0
    assert end["child_live_effect_rate_per_successful_birth"] == 1
    assert end["next_generation_retention_rate_per_child"] is None
    # A missing birth snapshot is unknown, even when the child still exists.
    item = _event(1)
    item.pop("structural_child")
    second = tick.write_generation(runner=runner, run_dir="", generation=1,
                                   alive_after_agents=agents, birth_contexts=[item])
    assert second["child_live_effect_rate_per_successful_birth"] is None
    assert second["child_links"][0]["child_live_effect_present"] is None
    assert second["next_generation_retention_rate_per_child"] == pytest.approx(1/520)
    third = tick.write_generation(runner=runner, run_dir="", generation=2,
                                  alive_after_agents=agents, birth_contexts=[])
    assert third["two_generation_retention_rate_per_child"] == pytest.approx(1/520)
    total = runner._structural_tick_reproduction_funnel_total
    assert total["child_live_effect_rate_per_successful_birth"] is None
    assert total["next_generation_retention_rate_per_child"] == pytest.approx(2/521)


@pytest.mark.parametrize("module", [selection, tick])
def test_unexposed_rates_stay_missing(module):
    result = module._opportunity_conditioned_rates(dict(attack_chosen_count=2, evaluated_decisions=8))
    assert result["chosen_action_rate_per_decision"] == 0.25
    assert result["chosen_action_rate_per_potential_linked_opportunity"] is None
    if module is selection:
        assert result["attack_chosen_per_attack_executable"] is None
