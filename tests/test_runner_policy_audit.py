"""Policy boundary and inheritance regressions for the public engine audit."""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from agents.agent import Agent
from agents.agent_policy import MLPPolicy
from agents.genome import Genome
from agents.gru_policy import GRUPolicy
from agents.perception import apply_perception_masks, express_perception
from evolution import reproduction
from evolution.population_pkg import spawn
from simulation.rng_manager import RNGManager
from simulation.runner_pkg import runner_policy
from simulation.runner_pkg.runner_bank import BankMixin
from simulation.runner_pkg.runner_config import SimConfig


class _Runner(runner_policy.PolicyMixin, BankMixin):
    def __init__(self):
        self.sim_cfg = SimConfig()
        self.sim_cfg.policy_deterministic_actions = True
        self.env_cfg = SimpleNamespace(view_radius=2, max_energy=100.0, start_health=100.0)
        self.env = SimpleNamespace(
            get_local_observations=lambda ids: np.full((len(ids), 25), 0.75, dtype=np.float32)
        )
        self.device = self._bank_device = torch.device("cpu")
        self._bank_dtype = torch.float32
        self._obs_size = 27
        self._hidden = self._gru_hidden = 64
        self._out = 7
        self.rng_manager = RNGManager(42)
        self.pop = SimpleNamespace(max_slots=4, agents={})
        self.pop_cfg = SimpleNamespace(population_size=2)
        self._W1 = None
        self._gru_inited = False
        self._bank_dirty_mlp = self._bank_dirty_gru = True
        self._ensure_bank()
        self._ensure_gru_bank()

    def resolve_developmental_expression_for_agent(self, agent):
        return {"effective": {}}


def _agent(uid=1, width=0):
    genome = Genome.random(random.Random(uid))
    genome.memory_dim = width
    genome.use_gru = width > 0
    genome.action_temperature = 1.0
    genome.aggression_bias = 0.0
    genome.drive_logit_gain = 0.0
    genome.hidden_size = 64
    genome.refresh_canonical_payload_cache()
    agent = Agent(
        agent_id=uid, genome=genome,
        policy=(GRUPolicy if width else MLPPolicy)(27, 64, 7),
        energy=90.0, health=90.0,
    )
    agent.slot = 0
    agent.slot_token = uid
    return agent


def test_stride_uses_the_same_visible_inputs_and_identity_temperature(monkeypatch):
    runner = _Runner()
    cfg = runner.sim_cfg
    cfg.enable_evolvable_sensor_channel_mask = True
    cfg.force_minimal_sensor_channels_enabled = True
    cfg.enable_evolvable_sensor_radius = True
    cfg.force_min_sensor_radius = True
    cfg.identity_gate_enable = True
    cfg.identity_gate_mode = "temperature"
    cfg.identity_gate_adult_only = False
    cfg.identity_gate_strength = 0.5
    agent = _agent()
    forward = runner_policy.forward_batched_mlp
    seen = []

    def spy(x, *args, **kwargs):
        seen.append((x.clone(), kwargs["action_temperature"].clone()))
        return forward(x, *args, **kwargs)

    monkeypatch.setattr(runner_policy, "forward_batched_mlp", spy)
    first = runner._batched_actions([agent])
    cached = runner._batched_actions_k([agent], 3)
    np.testing.assert_array_equal(cached, np.repeat(first[:, None], 3, axis=1))
    assert len(seen) == 2
    for x, temperature in seen:
        assert x[0, 0] == 0 and x[0, 12] == 0.75 and x[0, 25] == 0
        assert temperature.item() == pytest.approx(0.5)


@pytest.mark.parametrize("capability", ["live_modules", "observation_routing", "output_routing", "development"])
def test_direct_stride_override_cannot_silently_drop_structural_routing(capability):
    runner = _Runner()
    setattr(runner.sim_cfg, f"structural_{capability}_enable", True)
    with pytest.raises(RuntimeError, match="POLICY_STRIDE_UNSUPPORTED"):
        runner._batched_actions_k([_agent()], 2)


@pytest.mark.parametrize("channels", [1, 8, 9, 10])
def test_masks_cover_every_local_channel_and_both_physiological_inputs(channels):
    cfg = SimConfig()
    cfg.enable_evolvable_sensor_channel_mask = True
    cfg.force_minimal_sensor_channels_enabled = True
    cfg.enable_evolvable_sensor_radius = True
    cfg.force_min_sensor_radius = True
    env = SimpleNamespace(view_radius=2)
    local = np.ones((1, channels * 25), dtype=np.float32)
    energy = np.ones(1, dtype=np.float32)
    health = energy.copy()
    agent = _agent()
    apply_perception_masks(
        local=local, energy_norm=energy, health_norm=health,
        agents=[agent], env_cfg=env, sim_cfg=cfg,
    )
    assert np.all(local.reshape(channels, 25)[:, 0] == 0)
    assert local[0, 12] == 1
    assert energy[0] == health[0] == 0
    cfg.force_min_sensor_radius = False
    cfg.force_default_sensor_radius = True
    env.view_radius = 3
    expr = express_perception(agent.genome, env_cfg=env, sim_cfg=cfg)
    assert expr.active_sensor_radius == expr.default_sensor_radius < expr.max_sensor_radius


def test_bank_growth_and_slot_reuse_clear_only_the_departed_gru():
    runner = _Runner()
    runner._gru_pack[1].fill_(2.0)
    runner._grow_mlp_bank(max_slots=16)
    fields = [runner._Wih, runner._Whh, runner._Hmem, runner._gru_pack]
    for field in fields:
        assert field.shape[0] == 16
        field[0].fill_(1.0)
    replacement = _agent(99)
    replacement._bank_token = 1
    runner._bank_dirty_mlp = False
    runner._sync_bank_for_agents([replacement])
    assert all(torch.count_nonzero(field[0]).item() == 0 for field in fields)
    assert torch.all(runner._gru_pack[1] == 2.0)


def test_resumed_agent_uses_hereditary_policy_when_controller_is_lazy():
    runner = _Runner()
    agent = _agent(3, width=16)
    agent.policy = None
    agent._bank_token = agent._gru_bank_token = agent.slot_token
    runner._mlp_pack.zero_()
    runner._gru_pack.zero_()
    runner._mlp_pack[0, -7] = 5.0
    runner._gru_pack[0, -4] = 5.0
    assert runner._probe_action_probs([agent])[0].argmax() == 3


@pytest.mark.parametrize(("width", "candidate"), [(0, 8), (8, 0), (8, 16)])
def test_linked_midpoint_respects_controller_family_while_permitting_width_updates(
    width, candidate, monkeypatch
):
    parents = [_agent(i, width=width) for i in (1, 2)]
    rm = RNGManager(19)
    cfg = SimpleNamespace(inheritance_profile="diploid_linkage_v1", genome_c1_enable=False, genome_c2_enable=False)
    monkeypatch.setattr(reproduction, "_mutate_memory_dim_step", lambda *args: candidate)
    child = reproduction.crossover_genome(
        parents[0].genome, parents[1].genome, rm.py_rng("mutation"),
        sim_cfg=cfg, rng_manager=rm,
        structural_identity_context={"parent_agent_ids": [1, 2], "child_agent_id": 3},
    )
    chosen = spawn._linked_memory_policy_donor(child, *parents)
    clone = spawn._clone_linked_policy_controller(chosen.policy)
    spawn._validate_linked_memory_controller(child, chosen, clone)
    assert child.memory_dim == (candidate if bool(width) == bool(candidate) else width)
    assert child.use_gru is bool(width)
    assert type(clone) is type(chosen.policy)
    assert clone is not chosen.policy


@pytest.mark.parametrize(("stride", "numpy_mode"), [(1, False), (2, False), (2, True)])
@pytest.mark.parametrize(("field", "value"), [("action_temperature", float("nan")), ("drive_logit_gain", -float("inf"))])
def test_bad_policy_scalars_are_rejected_before_sampling(stride, numpy_mode, field, value):
    runner = _Runner()
    runner.sim_cfg.perf_policy_cpu_numpy_forward_enable = numpy_mode
    agent = _agent()
    setattr(agent.genome, field, value)
    with pytest.raises(ValueError, match="nonfinite policy"):
        runner._batched_actions_k([agent], stride)


@pytest.mark.parametrize("deterministic", [True, False])
def test_nan_logit_cannot_win_or_consume_a_choice_draw(deterministic):
    runner = _Runner()
    runner.sim_cfg.policy_deterministic_actions = deterministic
    logits = torch.tensor([[0.1, 0.2, 5.0, float("nan"), 0.0, 0.0, 0.0]])
    before = runner_policy.policy_forward_boundary_rng_snapshot(runner, device="cpu")
    with pytest.raises(ValueError, match="nonfinite policy"):
        runner_policy.sample_policy_forward_boundary_actions(runner, logits)
    assert runner_policy.policy_forward_boundary_rng_snapshot(runner, device="cpu") == before


@pytest.mark.parametrize("width", [0, 16])
def test_numpy_and_torch_clamp_negative_drive_gain_equally(width):
    runner = _Runner()
    agent = _agent(width=width)
    agent.genome.drive_logit_gain = -2.0
    runner._drive_hunger = [1.0]
    runner._drive_pain = runner._drive_fear = runner._drive_fatigue = [0.0]
    with torch.no_grad():
        for param in agent.policy.parameters():
            param.zero_()
        bias = agent.policy.head.bias if width else agent.policy.net[4].bias
        bias[runner_policy.ACT_GATHER] = 0.5
    runner.sim_cfg.perf_policy_cpu_numpy_forward_enable = True
    assert runner._policy_cpu_numpy_forward_requested()
    numpy_actions = runner._batched_actions_k([agent], 3)
    runner.sim_cfg.perf_policy_cpu_numpy_forward_enable = False
    torch_actions = runner._batched_actions_k([agent], 3)
    np.testing.assert_array_equal(numpy_actions, torch_actions)
    assert np.all(numpy_actions == runner_policy.ACT_GATHER)


def test_partial_perception_batch_rejected_before_mutating_any_row():
    local = np.ones((2, 25), dtype=np.float32)
    cfg = SimConfig()
    cfg.force_min_sensor_radius = True
    with pytest.raises(ValueError, match="one row per agent"):
        apply_perception_masks(
            local=local, energy_norm=np.ones(1), health_norm=np.ones(2),
            agents=[_agent(1), _agent(2)], sim_cfg=cfg, env_cfg=SimpleNamespace(view_radius=2),
        )
    assert np.all(local == 1)


def test_zero_memory_mutation_probability_still_uses_only_the_gate_draw():
    class Fixed:
        draws = 0

        def random(self):
            self.draws += 1
            return 0.0

    rng = Fixed()
    assert reproduction._mutate_memory_dim_step(16, rng, 0.0) == 16
    assert rng.draws == 1


def test_explicit_zero_lane_gru_remains_consistent_only_in_linked_inheritance():
    parents = [_agent(i, width=8) for i in (1, 2)]
    for agent in parents:
        agent.genome.memory_dim = 0
        agent.genome.refresh_canonical_payload_cache()
    rm = RNGManager(1)
    cfg = SimpleNamespace(inheritance_profile="diploid_linkage_v1", genome_c1_enable=False, genome_c2_enable=False)
    child = reproduction.crossover_genome(
        parents[0].genome, parents[1].genome, rm.py_rng("mutation"),
        sim_cfg=cfg, rng_manager=rm,
        structural_identity_context={"parent_agent_ids": [1, 2], "child_agent_id": 3},
    )
    donor = spawn._linked_memory_policy_donor(child, *parents)
    spawn._validate_linked_memory_controller(child, donor, donor.policy)
    assert child.use_gru is True and child.memory_dim == 0
    child.use_gru = False
    with pytest.raises(RuntimeError, match="inconsistent"):
        spawn._validate_linked_memory_controller(child, donor, donor.policy)


def test_missing_recurrent_storage_can_be_created_only_without_live_grus():
    from engine.perf.cxxbackbone10_resident_state_owner import (
        _gru_pack_tensor_for_projection, _hmem_tensor_for_projection,
    )

    runner = _Runner()
    runner.sim_cfg.native_runtime_fixed_policy_family = "mixed"
    runner.pop.agents = {1: _agent()}
    runner._Hmem = None
    runner._gru_pack = None
    assert _hmem_tensor_for_projection(runner, 4).shape == (4, 64)
    assert torch.count_nonzero(_gru_pack_tensor_for_projection(runner, 4)) == 0
    runner.pop.agents[2] = _agent(2, 8)
    with pytest.raises(RuntimeError, match="missing: hmem"):
        _hmem_tensor_for_projection(runner, 4)
    with pytest.raises(RuntimeError, match="missing: gru_pack"):
        _gru_pack_tensor_for_projection(runner, 4)


def test_memory_ladder_tie_rule_and_positive_floor_are_explicit():
    class Scripted:
        def __init__(self, value):
            self.value = value

        def random(self):
            return self.value

        def choice(self, choices):
            assert list(choices) == [-1, 1]
            return 1

    # Legacy Python and the native owners snap exact ties downward.
    widths = [0, 8, 16, 32, 64]
    for low, high in zip(widths, widths[1:]):
        assert reproduction._snap_memory_dim((low + high) // 2) == low
    assert reproduction._mutate_memory_dim_step(16, Scripted(0.00199), 0.001) == 32
    assert reproduction._mutate_memory_dim_step(16, Scripted(0.002), 0.001) == 16


def test_stochastic_stride_retains_the_declared_draw_schedule():
    runner = _Runner()
    runner.sim_cfg.policy_deterministic_actions = False
    mlp, gru = _agent(1), _agent(2, 8)
    gru.slot = 1
    # Zero logits isolate the draw schedule from random model initialization.
    with torch.no_grad():
        for agent in (mlp, gru):
            for parameter in agent.policy.parameters():
                parameter.zero_()
    reference = RNGManager(42)
    expected = reference.policy_np.random(7 * 4, dtype=np.float32).reshape(4, 7).argmax(axis=1)
    actual = runner._batched_actions_k([mlp, gru], 3)
    np.testing.assert_array_equal(actual[0], expected[:3])
    np.testing.assert_array_equal(actual[1], np.repeat(expected[3], 3))
    runner._batched_actions_k([mlp, gru], 1)
    np.testing.assert_array_equal(
        runner.rng_manager.policy_np.random(9, dtype=np.float32),
        reference.policy_np.random(9, dtype=np.float32),
    )
