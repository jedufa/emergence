"""Birth placement tests with real world slots, agent IDs and policy banks."""

import pytest

from env.env_config import EnvConfig
from evolution.population_pkg.population_config import PopConfig
from simulation.metrics_pkg.noop_loggers import NoOpMetricsLogger
from simulation.runner import SimulationRunner
from simulation.runner_pkg.runner_config import SimConfig
from simulation.runnercore import tick_loop
from simulation.runnercore.tick_state import import_generation_state


def _runner(tmp_path, *, mate, first_id):
    cfg = SimConfig(
        seed=4444, generations=1, steps_per_generation=3,
        device="cpu", bank_device="cpu", behavior_log_enable=False,
    )
    cfg.chemistry_functional_coupling_enable = False
    cfg.lineage_reproduction_funnel_reporting_enable = False
    cfg.lineage_reproduction_funnel_write_events = False
    cfg.runnercore32_full_birth_inline_grid_scan_enable = True
    cfg.runnercore25_full_birth_resident_newborn_attach_enable = False
    env = EnvConfig(width=8, height=8)
    env.reproduce_requires_mate = mate
    env.reproduce_try_prob = 1.0
    env.reproduce_min_energy_buffer = 0.1
    env.reproduce_parent_energy_share = 0.25
    env.reproduce_cooldown_steps = 8
    sim = SimulationRunner(
        env_cfg=env,
        pop_cfg=PopConfig(population_size=3, slot_factor=3),
        sim_cfg=cfg, logger=NoOpMetricsLogger(), run_dir=str(tmp_path), perf=False,
    )
    sim.pop.next_id = first_id
    sim.pop.init_random(preserve_agent_ids=True)
    sim._ensure_bank()
    for agent, pos in zip(sim.pop.alive_agents(), [(2, 2), (2, 3), (6, 6)], strict=True):
        sim.env.add_agent(agent.agent_id, pos=pos)
        agent.energy = 80.0
        agent.repro_cooldown = 0
    sim._start_generation(0)
    return sim


@pytest.mark.parametrize("first_id", [1, 90001])
@pytest.mark.parametrize("array_owned", [False, True])
def test_inline_grid_mates_are_biological_neighbors(tmp_path, first_id, array_owned):
    sim = _runner(tmp_path, mate=True, first_id=first_id)
    parent, mate, distant = sim.pop.alive_agents()
    if array_owned:
        state = import_generation_state(sim, generation=0, profile="supported_fast_runner_v2")
        result = tick_loop._runnercore34_handle_mate_births_resident_decision(
            sim, state, [parent.agent_id], 0, 0, {}, gen=0, tick=0,
        )
    else:
        result = sim._handle_births([parent], 0, 0, {})
    assert result == (1, 0)
    assert parent.energy == mate.energy == 60.0
    assert distant.energy == 80.0
    child, = [agent for agent in sim.pop.alive_agents() if agent.agent_id > distant.agent_id]
    assert child.stats.patch_habitat_lineage_id == parent.stats.patch_habitat_lineage_id
    assert set(child.stats.parent_ids) == {parent.agent_id, mate.agent_id}
    assert set(child.stats.parent_lineage_ids) == {parent.stats.lineage_id, mate.stats.lineage_id}
    assert child.stats.lineage_depth == 1


@pytest.mark.parametrize("mate", [True, False])
@pytest.mark.parametrize("array_owned", [False, True])
def test_birth_rejection_refunds_both_parents_and_releases_only_newborn(
    tmp_path, monkeypatch, mate, array_owned,
):
    sim = _runner(tmp_path, mate=mate, first_id=1)
    first, second, unrelated = sim.pop.alive_agents()
    state = import_generation_state(sim, generation=0, profile="supported_fast_runner_v2")
    # Death settlement has its own stable ordering. A failed newborn must
    # never trigger a sweep of unrelated pending deaths.
    unrelated.alive = False
    initial_ids = set(sim.pop.agents)
    free = set(sim.pop._slots.free_slots)
    newborn_id = sim.pop.next_id

    def reject(agent_id, *, pos):
        assert agent_id == newborn_id
        raise ValueError("occupied")

    monkeypatch.setattr(sim.env, "add_agent", reject)
    if not array_owned:
        result = sim._handle_births([first], 0, 0, {})
    elif mate:
        result = tick_loop._runnercore34_handle_mate_births_resident_decision(
            sim, state, [first.agent_id], 0, 0, {}, gen=0, tick=0,
        )
    else:
        result = tick_loop._runnercore3_handle_no_mate_births_fast_boundary(
            sim, state, [first], 0, 0, {},
        )
    assert result == (0, 1)
    for agent in (first, second):
        assert agent.energy == 80.0
        assert agent.repro_cooldown == 0
        assert agent.stats.offspring_count == 0
        assert agent.stats.first_repro_step is None
        assert state.energy[agent.slot] == 80.0
        assert state.repro_cooldown[agent.slot] == 0
        assert state.offspring_count[agent.slot] == 0
    assert set(sim.pop.agents) == initial_ids
    assert set(sim.pop._slots.free_slots) == free
    assert newborn_id not in sim.env._agent_id_to_world_slot


def test_structural_recording_observes_birth_without_committing_development(tmp_path):
    from simulation.metrics_pkg import structural_tick_reproduction_funnel as reporting
    sim = _runner(tmp_path, mate=True, first_id=90001)
    sim.sim_cfg.structural_tick_reproduction_funnel_reporting_enable = True
    parent, mate, _ = sim.pop.alive_agents()
    before = dict(sim._dev_expr_cache)
    before_stats = set(vars(parent.stats))
    assert reporting.event_snapshot(sim, parent, stage="probe")["observed"]
    assert before == sim._dev_expr_cache
    assert set(vars(parent.stats)) == before_stats
    assert sim._handle_births([parent], 0, 0, {}) == (1, 0)
    events = sim._lineage_reproduction_funnel_birth_contexts_gen
    assert len(events) == 1
    birth, = events
    assert birth["structural_parent"]["agent_id"] == parent.agent_id
    assert birth["structural_mate"]["agent_id"] == mate.agent_id
    assert birth["structural_child"]["agent_id"] == birth["child_id"]
    assert birth["structural_child"]["observed"]
    summary = reporting.write_generation(
        runner=sim, run_dir="", generation=0, alive_after_agents=[], birth_contexts=events,
    )
    assert summary["child_observed_count"] == 1
    assert summary["child_links"][0]["child_alive_generation_end"] == 0


def test_extinction_reinitialization_never_reuses_previous_identifiers(tmp_path):
    runner = _runner(tmp_path, mate=False, first_id=90001)
    next_id = runner.pop.next_id
    for agent in runner.pop.alive_agents():
        agent.alive = False
    runner.pop.reproduce_and_cull()
    assert [a.agent_id for a in runner.pop.alive_agents()] == list(range(next_id, next_id + 3))


def test_corridor_lone_home_parent_never_enters_distinct_parent_loop(tmp_path, monkeypatch):
    from evolution.population_pkg import core

    pop = _runner(tmp_path, mate=False, first_id=90001).pop
    permitted = pop.alive_agents()[0]
    monkeypatch.setattr(core, "corridor_cp0_central_place_eligibility_enabled", lambda *args: True)
    monkeypatch.setattr(core, "corridor_cp0_filter_home_eligible_agents", lambda *args: [permitted])
    eligible, candidates = pop._refill_candidates(pop.alive_agents()[:2])
    assert eligible == [permitted]
    assert candidates == []


def test_fertility_and_mate_absence_do_not_emit_failed_conception_rows():
    from types import SimpleNamespace
    import numpy as np
    from engine.tensor_world.c4_events import _birth_event_count_for_world

    population = SimpleNamespace(
        decision_count=[6], birth_count=[0],
        decision_parent_slots=np.zeros((1, 6), dtype=np.int64),
        decision_reason_codes=np.asarray([[4, 5, 6, 10, 11, 12]], dtype=np.int32),
    )
    bundle = SimpleNamespace(capacity=6, population=population)
    assert _birth_event_count_for_world(bundle, 0) == 2
    population.decision_reason_codes[0, -1] = 13
    assert _birth_event_count_for_world(bundle, 0) is None
