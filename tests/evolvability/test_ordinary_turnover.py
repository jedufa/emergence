"""Regression cases for the ordinary, host-side evolutionary boundary."""

import json
import random
from types import SimpleNamespace

import pytest

from env.env_config import EnvConfig
from evolution.population_pkg.core import Population
from evolution.population_pkg.population_config import PopConfig
from evolution.selection import fitness
from simulation.metrics_pkg.behavior import BehaviorLogger
from simulation.runner_pkg.runner_selection import SelectionMixin


def _agent(aid):
    stats = SimpleNamespace(
        survival_steps=10, energy_collected=aid, offspring_count=0, attacks=0,
        pred_err_sum=1000 * aid, pred_err_count=1, episode0_pred_err_sum=aid,
        episode0_pred_err_count=1, late_pred_err_sum=aid, late_pred_err_count=1,
    )
    return SimpleNamespace(agent_id=aid, stats=stats, alive=True)


def _population():
    # Keep real selection and mating, substitute only storage/child construction.
    pop = object.__new__(Population)
    pop.sim_cfg = SimpleNamespace(
        behavior_log_enable=True, disable_prediction_error_selection_pressure=True,
        episode0_fitness_weight=1.0, late_pred_cost_enable=True, late_pred_cost_weight=1.0,
    )
    pop.env_cfg = EnvConfig()
    pop.pop_cfg = PopConfig(population_size=6, parent_fraction=0.5, cull_fraction=0.5)
    pop.agents = {i: _agent(i) for i in range(1, 8)}
    pop.rng = random.Random(123)
    pop.remove_dead = lambda: setattr(pop, "agents", {a.agent_id: a for a in pop.alive_agents()})
    pop._maybe_apply_trait_injection_post_selection_pre_mutation = lambda: []

    def make_child(parent_a, parent_b, energy):
        child = _agent(max(pop.agents) + 1)
        pop.agents[child.agent_id] = child
        return child

    pop.make_child = make_child
    return pop


def test_newborn_overflow_keeps_fractional_turnover_and_logs_actual_parents(tmp_path):
    runner = SelectionMixin()
    pop = runner.pop = _population()
    runner.sim_cfg = pop.sim_cfg
    runner.pop_cfg = pop.pop_cfg
    runner.behavior_logger = BehaviorLogger(tmp_path, {})
    runner.behavior_logger.start_generation(0, range(1, 7))

    eligible, selected = runner._selection_and_behaviors(
        0, pop.alive_agents(), set(range(1, 7)), set(pop.agents), {},
    )
    assert eligible == {5, 6, 7}
    assert selected == {6, 7}
    pop.reproduce_and_cull()
    runner.behavior_logger.record_turnover(0, pop._structural_selection_funnel_turnover_gen)
    row = json.loads((tmp_path / "turnover.jsonl").read_text())
    assert row["retained_ids"] == [5, 6, 7]
    assert runner.behavior_logger._data[5].kept_next == 1
    assert row["hardcap_culled_ids"] == [1]
    assert set(row["refill_parent_pool_ids"]) == selected
    assert [birth["child_id"] for birth in row["refill_births"]] == [8, 9, 10]
    for birth in row["refill_births"]:
        assert {birth["parent_a_id"], birth["parent_b_id"]} == selected


def test_legacy_overflow_has_no_parent_draws():
    pop = _population()
    pop.pop_cfg.turnover_on_overflow = False
    pop.reproduce_and_cull()
    assert sorted(pop.agents) == list(range(2, 8))
    assert not pop._structural_selection_funnel_turnover_gen["actual_refill_parent_pool_ids"]


@pytest.mark.parametrize("split_weight", [0.0, 0.75])
def test_prediction_ablation_and_offspring_weight_change_actual_ranking(split_weight):
    pop = _population()
    pop.sim_cfg.episode0_pred_err_fitness_weight = split_weight
    runner = SelectionMixin()
    runner.sim_cfg = pop.sim_cfg
    a = pop.agents[1]
    assert pop._effective_fitness(a) == runner._effective_fitness(a) == fitness(a)
    pop.sim_cfg.disable_prediction_error_selection_pressure = False
    assert pop._effective_fitness(a) == runner._effective_fitness(a) < fitness(a)
    assert pop._rank_agents_effective(pop.alive_agents())[0] is a
    pop.sim_cfg.disable_prediction_error_selection_pressure = True
    a.stats.offspring_count = 1
    assert pop._rank_agents_effective(pop.alive_agents())[0] is a
    pop.sim_cfg.offspring_fitness_weight = 0.0
    assert pop._rank_agents_effective(pop.alive_agents())[0] is pop.agents[7]


def test_single_home_eligible_survivor_cannot_be_both_parents(monkeypatch):
    from evolution.population_pkg import core

    pop = _population()
    pop.env = object()
    monkeypatch.setattr(core, "corridor_cp0_central_place_eligibility_enabled", lambda *args: True)
    monkeypatch.setattr(core, "corridor_cp0_filter_home_eligible_agents", lambda env, agents: agents[:1])
    pop.reproduce_and_cull()
    assert sorted(pop.agents) == [5, 6, 7]
    assert pop._structural_selection_funnel_turnover_gen["status"] == "insufficient_refill_parents"


def test_generation_start_clears_previous_jitter_penalty_only():
    from simulation.runner_pkg.runner_ticks_init import TickInitMixin

    pop = _population()
    agent = pop.agents[2]
    stats = agent.stats
    stats.drive_jitter = 50.0
    stats.prev_drive_delta = [0.2, 0.3, 0.1, 0.2]
    stats.episode0_drive_jitter_sum = 1.0
    previous = pop._effective_fitness(agent)
    TickInitMixin()._init_generation_tick_state([agent])
    assert stats.drive_jitter == 0.0
    assert stats.prev_drive_delta == [0.2, 0.3, 0.1, 0.2]
    assert stats.episode0_drive_jitter_sum == 1.0
    assert pop._effective_fitness(agent) == pytest.approx(previous + 50 * 0.08)
