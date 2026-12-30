"""Rest, recovery and shock regressions independent of the selected runner."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from simulation.runner_pkg.runner_rest import RestMixin
from simulation.runner_pkg.runner_shock import ShockMixin
from simulation.runner_pkg.runner_ticks_common import ACT_REST
from simulation.runner_pkg.runner_ticks_recovery import TickRecoveryMixin
from simulation.runnercore import tick_loop


class _Runner(TickRecoveryMixin, RestMixin, ShockMixin):
    def __init__(self):
        self.env = SimpleNamespace(remove_agent=Mock())
        self.env_cfg = SimpleNamespace(enable_injury=True, injury_recover_per_rest_step=0.25)
        self.sim_cfg = SimpleNamespace(
            enable_rest_charge=True, rest_streak_free=1,
            rest_charge_energy=1.5, rest_charge_growth=0.5,
        )


@pytest.mark.parametrize("array_owned", [False, True])
def test_rest_accounts_only_new_charges_and_deaths(array_owned, monkeypatch):
    sim = _Runner()
    prior_paid = 50.0
    rest_streaks = {}
    if array_owned:
        monkeypatch.setattr(tick_loop, "invalidate_action_cache_slot", Mock())
        monkeypatch.setattr(tick_loop, "record_churn_event", Mock())
        state = SimpleNamespace(
            alive=np.array([True]), energy=np.array([2.5]), health=np.array([1.0]),
            injury=np.array([1.0]), rest_streak=np.array([0]),
            counters=SimpleNamespace(death_events_applied=0),
            idle_charge_paid=np.array([prior_paid]), slot_for_agent_id=lambda aid: 0,
        )

        def tick(deaths):
            return tick_loop._apply_rest_and_combat(
                state, sim, np.array([4]), np.array([ACT_REST]), deaths,
                rest_streaks=rest_streaks, injury_recover_mult=1.0,
            )
    else:
        agent = SimpleNamespace(agent_id=4, alive=True, energy=2.5, health=1.0, injury=1.0,
                                stats=SimpleNamespace(idle_charge_paid=prior_paid))

        def tick(deaths):
            return sim._apply_rest_and_recovery(
                [agent], np.array([ACT_REST]), rest_streaks, 1.0, deaths,
            )

    deaths = 7
    for total, count in [(0.0, 0), (1.5, 0), (3.5, 1), (3.5, 1)]:
        deaths = tick(deaths)
        assert sim._idle_charge_total_gen == total
        assert sim._idle_charge_deaths_gen == count
        assert deaths == 7 + count
    sim.env.remove_agent.assert_called_once_with(4)
    assert (state.idle_charge_paid[0] if array_owned else agent.stats.idle_charge_paid) == prior_paid + 3.5
    assert (state.injury[0] if array_owned else agent.injury) == 0.5


def test_rest_helper_matches_tick_deficit_default_and_growth():
    sim = _Runner()
    agent = SimpleNamespace(energy=2.5, health=1.0)
    assert sim._apply_rest_charge(agent, 1) == (0.0, False)
    assert sim._apply_rest_charge(agent, 2) == (1.5, False)
    assert sim._apply_rest_charge(agent, 3) == (2.0, True)


@pytest.mark.parametrize("pulsed", [True, False])
@pytest.mark.parametrize("duration", [0, 1, 3])
def test_shock_onset_counts_against_duration_without_extra_draws(pulsed, duration):
    sim = _Runner()
    sim._shock_rng = Mock()
    sim._shock_rng.random.return_value = 0.2
    sim._shock_rng.randint.return_value = 0
    sim.sim_cfg = SimpleNamespace(
        shock_pulsed=pulsed, shock_start_prob=1.0,
        shock_brutal_min=duration, shock_brutal_max=duration,
        shock_duration_min=duration, shock_duration_max=duration,
        shock_calm_min=2, shock_calm_max=2,
        shock_cooldown_min=2, shock_cooldown_max=2,
    )
    expected = ([True] * duration + [False] * 2) * 2
    assert [sim._shock_active(gen) for gen in range(len(expected))] == expected
    assert sim._shock_rng.random.call_count == sim._shock_rng.randint.call_count == 4 * len(expected)


def test_recovery_honors_each_streak_even_with_no_idle_charge():
    sim = _Runner()
    sim.env_cfg.enable_scar = True
    sim.env_cfg.injury_recover_requires_streak = 2
    sim.env_cfg.scar_recover_requires_streak = 3
    sim.env_cfg.scar_recover_per_rest_step = 0.125
    sim.sim_cfg.enable_rest_charge = False
    a = SimpleNamespace(agent_id=1, alive=True, injury=1.0, scar=1.0, energy=3.0)
    streaks = {}
    for expected in [(1.0, 1.0), (0.75, 1.0), (0.5, 0.875)]:
        sim._apply_rest_and_recovery([a], np.array([ACT_REST]), streaks, 1.0, 0)
        assert (a.injury, a.scar) == expected
        assert a.energy == 3.0


def test_attack_attempts_are_retained_if_attacker_later_dies():
    from simulation.runner_pkg.runner_ticks_combat import TickCombatMixin, ACT_ATTACK
    sim = _Runner()
    sim.env_cfg.enable_combat = True
    attacker = SimpleNamespace(alive=False, stats=SimpleNamespace(attacks=0))
    assert TickCombatMixin._handle_attacks(sim, [attacker], [ACT_ATTACK], 1, 0.0) == (1, 0.0)
    assert attacker.stats.attacks == 1


def test_post_action_cost_exhausts_energy_and_commits_death():
    from env.env_config import EnvConfig
    from env.gridworld_pkg.world import GridWorld
    from simulation.runner_pkg.runner_config import SimConfig
    from simulation.runner_pkg.runner_ticks_env_apply import TickEnvApplyMixin
    cfg = EnvConfig(
        width=4, height=4, enable_biomes=False, enable_injury=False, enable_scar=False,
        enable_combat=False, gru_cost_base=5.0, gru_cost_per_dim=0.0,
    )
    sim = TickEnvApplyMixin()
    sim.env_cfg = cfg
    sim.sim_cfg = SimConfig()
    sim.rng_manager = None
    sim.env = GridWorld(cfg, seed=13, rng=np.random.default_rng(13))
    sim.env.add_agent(1, pos=(2, 2))
    agent = SimpleNamespace(
        agent_id=1, alive=True, energy=1.0, health=10.0, injury=0.0, scar=0.0,
        genome=SimpleNamespace(use_gru=True, gru_hidden_dim=8, memory_dim=8),
        stats=SimpleNamespace(energy_collected=0.0, survival_steps=0),
    )
    deaths, _ = sim._apply_env_tick(
        [agent], np.array([1], dtype=np.int32), np.array([ACT_REST], dtype=np.int32), {}, 0, 0.0,
    )
    assert deaths == 1
    assert not agent.alive
    assert agent.energy == 0.0
    assert sim.env.agent_grid[2, 2] == -1


@pytest.mark.parametrize("resident", [False, True])
def test_maintenance_records_only_available_energy_and_retires_depleted_agent(resident):
    from agents.maintenance import zeros_maintenance_state
    from simulation.runner_pkg.runner_config import SimConfig
    from simulation.runner_pkg.runner_ticks_maintenance import TickMaintenanceMixin
    sim = TickMaintenanceMixin()
    sim.sim_cfg = SimConfig(
        maintenance_enable=True, maintenance_energy_cost=10.0, maintenance_opportunity_cost_coeff=0.0,
    )
    sim.env = SimpleNamespace(remove_agent=Mock())
    sim.sim_cfg.cxxrewrite_resident_generation_maintenance_arrays_enable = resident
    sim.sim_cfg.cxxrewrite_resident_generation_runner_fail_closed = True
    if resident:
        sim._ensure_maintenance_arrays = lambda **kwargs: None
        sim._maintenance_state = np.stack([zeros_maintenance_state()])
        sim._maintenance_slot_token = np.array([1])
        sim._sync_maintenance_slot = lambda a: True
        sim._mirror_maintenance_slot_to_agent = lambda a: True
    agent = SimpleNamespace(
        agent_id=1, slot=0, slot_token=1, alive=True, energy=0.5, health=10.0, maintenance=None,
        stats=SimpleNamespace(maintenance_requests=0, maintenance_energy_spent_total=0.0,
                              maintenance_opportunity_cost_total=0.0),
    )
    assert sim._update_maintenance_state([agent], np.array([ACT_REST]), 0) == 1
    assert not agent.alive
    assert agent.energy == 0.0
    assert agent.stats.maintenance_energy_spent_total == 0.5
    sim.env.remove_agent.assert_called_once_with(1)


@pytest.mark.parametrize("alpha, expected", [(-1.0, 0.5), (0.0, 0.5), (0.25, 0.625), (1.0, 1.0)])
def test_identity_drift_ema_boundary(alpha, expected):
    from simulation.runner_pkg.runner_ticks_identity_drift import TickIdentityDriftMixin
    sim = TickIdentityDriftMixin()
    sim.sim_cfg = SimpleNamespace(
        identity_drift_enable=True, episode0_k=1, identity_probe_every_k=1,
        identity_drift_start_step=1, identity_drift_ema_alpha=alpha,
    )
    sim._pred_tick = 1
    sim._idprobe_baseline_probs = np.array([[1.0, 0.0]], dtype=np.float32)
    sim._idprobe_baseline_token = np.array([1], dtype=np.int32)
    sim._idprobe_drift_ema = np.array([0.5], dtype=np.float32)
    sim._ensure_identity_arrays = lambda: None
    sim._probe_action_probs = lambda _: np.array([[0.0, 1.0]], dtype=np.float32)
    agent = SimpleNamespace(slot=0, slot_token=1, stats=SimpleNamespace(survival_steps=5))
    sim._update_identity_drift([agent])
    assert sim._idprobe_drift_ema[0] == agent.stats.identity_drift_ema == expected


@pytest.mark.parametrize("resident", [False, True])
def test_maintenance_unrepresentable_time_rejected_before_debit(resident):
    from simulation.runner_pkg.runner_ticks_maintenance import TickMaintenanceMixin
    sim = TickMaintenanceMixin()
    sim.sim_cfg = SimpleNamespace(
        maintenance_enable=True, maintenance_delay_ticks=1,
        cxxrewrite_resident_generation_maintenance_arrays_enable=resident,
    )
    agent = SimpleNamespace(alive=True, energy=3.0)
    with pytest.raises(ValueError, match="maintenance tick"):
        sim._update_maintenance_state([agent], np.array([ACT_REST]), 2**24)
    assert agent.energy == 3.0
