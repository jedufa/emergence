from __future__ import annotations

import math
import random
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "engine"))

from agents.agent import Agent
from agents.agent_policy import MLPPolicy
from agents.batched_gru import forward_batched_gru
from agents.cognition import effective_memory_dim_for_genome, memory_cost_components
from agents.gru_policy import GRUPolicy
from agents.perception import (
    apply_perception_masks,
    express_perception,
    implemented_sensor_channel_mask,
    minimal_sensor_channel_mask,
)
from env.gridworld_pkg.patch_world import _wdl_delayed_hazard_observation_cue_map
from evolution.genome_upgrade_v2 import (
    RUNTIME_MEMORY_LADDER,
    GenomeUpgradeV2ExpressionV1,
    project_runtime_traits_v1,
)
from evolution.reproduction import (
    Genome,
    _inherit_memory_dim,
    _mutate_memory_dim_step,
    crossover_genome,
)
from evolution.structural_output_routing_v1 import (
    OUTPUT_ROUTING_SCHEMA_VERSION,
    ACTION_SEMANTIC_REGISTRY_VERSION,
    compile_agent_output_routing,
)
from simulation.runner_pkg.runner_bank import BankMixin
from simulation.runner_pkg.runner_config import SimConfig
from simulation.runner_pkg.runner_policy import PolicyMixin


class _DummyTorchRNG:
    def __init__(self, fill: float):
        self.fill = fill
        self.calls = 0

    def rand(self, shape, device=None, dtype=None):
        self.calls += 1
        return torch.full(shape, self.fill, device=device, dtype=dtype or torch.float32)


class _DummyNPStream:
    def __init__(self, fill: float):
        self.fill = fill
        self.calls = 0

    def random(self, n, dtype=np.float32):
        self.calls += 1
        return np.full((n,), self.fill, dtype=dtype)


class _DummyRNGManager:
    def __init__(self):
        self.torch_policy = _DummyTorchRNG(0.5)
        self.policy_np = _DummyNPStream(0.5)

    def torch_rng(self, stream: str, device: str):
        assert stream == "policy"
        return self.torch_policy


class _DummyEnv:
    def __init__(self, local_obs: np.ndarray):
        self._local_obs = local_obs

    def get_local_observations(self, agent_ids):
        return self._local_obs.copy()


class _DummyRunner(PolicyMixin, BankMixin):
    def __init__(self, *, sim_cfg, env_cfg, obs_size: int, local_obs: np.ndarray):
        self.sim_cfg = sim_cfg
        self.env_cfg = env_cfg
        self.device = torch.device("cpu")
        self._bank_device = torch.device("cpu")
        self._bank_dtype = torch.float32
        self._obs_size = obs_size
        self._hidden = 64
        self._gru_hidden = 64
        self._out = 7
        self.env = _DummyEnv(local_obs)
        self.rng_manager = _DummyRNGManager()
        self.pop = SimpleNamespace(max_slots=8, agents={})
        self.pop_cfg = SimpleNamespace(population_size=4)
        self._W1 = None
        self._gru_inited = False
        self._bank_dirty_mlp = True
        self._bank_dirty_gru = True
        self._ensure_bank()
        self._ensure_gru_bank()

    def resolve_developmental_expression_for_agent(self, agent):
        return {"effective": {}}


def section(name: str) -> None:
    print(f"\n=== {name} ===")


def test_batched_actions_vs_k() -> None:
    section("A07-001: _batched_actions_k drops perception masks, identity_gate, and switches RNG")
    torch.manual_seed(0)
    sim_cfg = SimConfig()
    sim_cfg.policy_deterministic_actions = False
    sim_cfg.enable_evolvable_sensor_channel_mask = True
    sim_cfg.force_minimal_sensor_channels_enabled = True
    sim_cfg.enable_evolvable_sensor_radius = True
    sim_cfg.force_min_sensor_radius = True
    sim_cfg.identity_gate_enable = True
    sim_cfg.identity_gate_mode = "temperature"
    sim_cfg.identity_gate_adult_only = False
    sim_cfg.identity_gate_strength = 0.9
    sim_cfg.identity_drift_cap = 3.0
    print(f"SimConfig default policy_tick_stride = {SimConfig().policy_tick_stride}")

    env_cfg = SimpleNamespace(
        view_radius=2,
        max_energy=100.0,
        start_health=100.0,
        patch_world_enable=False,
        patch_world_observation_enable=False,
        habacclim_enable=False,
        habacclim_observation_enable=False,
    )
    obs_size = 25 + 2
    local_obs = np.full((1, 25), 0.75, dtype=np.float32)

    g = Genome.random(random.Random(42))
    g.use_gru = False
    g.memory_dim = 0
    g.sensor_channel_mask = minimal_sensor_channel_mask()
    g.sensor_radius = 1
    g.action_temperature = 1.0
    g.aggression_bias = 0.0
    g.drive_logit_gain = 0.0
    pol = MLPPolicy(obs_size, 64, 7)
    with torch.no_grad():
        for p in pol.parameters():
            p.zero_()
        # Make action 0 depend solely on corner cell (0,0) (masked out when radius=1)
        pol.net[0].weight[0, 0] = 10.0
        pol.net[2].weight[0, 0] = 10.0
        pol.net[4].weight[0, 0] = 10.0
        # Make action 1 depend on self_energy (index 25, masked to 0 by force_minimal)
        pol.net[0].weight[1, 25] = 10.0
        pol.net[2].weight[1, 1] = 10.0
        pol.net[4].weight[1, 1] = 10.0
        # Make action 2 depend on local center cell (index 12), smaller logit than energy
        pol.net[0].weight[2, 12] = 1.0
        pol.net[2].weight[2, 2] = 1.0
        pol.net[4].weight[2, 2] = 1.0

    # Wait: corner cell (0,0) is channel 0 (local_grid_state), which IS kept by channel mask
    # and zeroed by radius=1 mask! So if radius=1 mask is applied, feature 0 = 0; if dropped, feature 0 = 0.75!
    # Also self_energy (feature 25) = 0.9 if channel mask dropped, 0.0 if applied!
    agent = Agent(agent_id=1, genome=g, policy=pol, energy=90.0, health=90.0)
    agent.slot = 0
    agent.slot_token = 1

    # Capture exact inputs fed into forward_batched_mlp by wrapping it
    import simulation.runner_pkg.runner_policy as rp_mod
    orig_fwd = rp_mod.forward_batched_mlp
    captured = {}

    def spy_mlp(x, w1, b1, w2, b2, w3, b3, attack_bias=None, action_temperature=None):
        captured["x"] = x.clone()
        captured["temp"] = action_temperature.clone()
        return orig_fwd(x, w1, b1, w2, b2, w3, b3, attack_bias=attack_bias, action_temperature=action_temperature)

    rp_mod.forward_batched_mlp = spy_mlp
    try:
        r1 = _DummyRunner(sim_cfg=sim_cfg, env_cfg=env_cfg, obs_size=obs_size, local_obs=local_obs)
        r1._batched_actions([agent])
        x1, t1 = captured["x"].clone(), captured["temp"].clone()
        rng1 = (r1.rng_manager.torch_policy.calls, r1.rng_manager.policy_np.calls)

        r2 = _DummyRunner(sim_cfg=sim_cfg, env_cfg=env_cfg, obs_size=obs_size, local_obs=local_obs)
        r2._batched_actions_k([agent], k=2)
        x2, t2 = captured["x"].clone(), captured["temp"].clone()
        rng2 = (r2.rng_manager.torch_policy.calls, r2.rng_manager.policy_np.calls)
    finally:
        rp_mod.forward_batched_mlp = orig_fwd

    print(f"k=1: corner[0]={x1[0,0].item():.3f} self_energy[25]={x1[0,25].item():.3f} self_health[26]={x1[0,26].item():.3f} temp={t1[0].item():.3f} rng(torch,np)={rng1}")
    print(f"k=2: corner[0]={x2[0,0].item():.3f} self_energy[25]={x2[0,25].item():.3f} self_health[26]={x2[0,26].item():.3f} temp={t2[0].item():.3f} rng(torch,np)={rng2}")


def test_perception_silent_noop_and_force_default() -> None:
    section("A07-002 & A07-003: perception.py >8-channel silent no-op and force_default_sensor_radius")
    g = Genome.random(random.Random(7))
    g.sensor_channel_mask = minimal_sensor_channel_mask()
    g.sensor_radius = 1

    # A07-002: 9 channels (8 patch + 1 WDL cue) with view_radius=1 (3x3=9 cells -> 81 local features)
    env_cfg = SimpleNamespace(
        view_radius=1,
        patch_world_enable=True,
        patch_world_observation_enable=True,
        wdl_delayed_hazard_enable=True,
        wdl_delayed_hazard_observation_enable=True,
    )
    sim_cfg = SimpleNamespace(
        enable_evolvable_sensor_channel_mask=True,
        force_minimal_sensor_channels_enabled=True,
        enable_evolvable_sensor_radius=True,
        force_min_sensor_radius=True,
    )
    local9 = np.ones((1, 81), dtype=np.float32)
    e9 = np.array([0.8], dtype=np.float32)
    h9 = np.array([0.7], dtype=np.float32)
    agent = SimpleNamespace(genome=g)
    apply_perception_masks(local=local9, energy_norm=e9, health_norm=h9, agents=[agent], env_cfg=env_cfg, sim_cfg=sim_cfg)
    print(f"9-channel local sum before=81.0 after={float(local9.sum()):.1f}, energy_norm={float(e9[0]):.2f}, health_norm={float(h9[0]):.2f}")

    # Contrast with 8-channel patch world (works)
    local8 = np.ones((1, 72), dtype=np.float32)
    e8 = np.array([0.8], dtype=np.float32)
    h8 = np.array([0.7], dtype=np.float32)
    apply_perception_masks(local=local8, energy_norm=e8, health_norm=h8, agents=[agent], env_cfg=env_cfg, sim_cfg=sim_cfg)
    print(f"8-channel local sum before=72.0 after={float(local8.sum()):.1f}, energy_norm={float(e8[0]):.2f}, health_norm={float(h8[0]):.2f}")

    # A07-003: force_default_sensor_radius when view_radius=3
    env_cfg_r3 = SimpleNamespace(view_radius=3, patch_world_enable=False, patch_world_observation_enable=False)
    sim_cfg_def = SimpleNamespace(enable_evolvable_sensor_radius=True, force_default_sensor_radius=True)
    expr = express_perception(g, env_cfg=env_cfg_r3, sim_cfg=sim_cfg_def)
    print(f"force_default_sensor_radius=True with view_radius=3 -> default_sensor_radius={expr.default_sensor_radius}, max_sensor_radius={expr.max_sensor_radius}, active_sensor_radius={expr.active_sensor_radius}")


def test_runner_bank_bugs() -> None:
    section("A07-004 & A07-005: runner_bank.py _grow_mlp_bank omits _gru_pack; _sync_bank_for_agents clears wrong attrs")
    sim_cfg = SimConfig()
    env_cfg = SimpleNamespace(view_radius=2, max_energy=100.0, start_health=100.0)
    r = _DummyRunner(sim_cfg=sim_cfg, env_cfg=env_cfg, obs_size=27, local_obs=np.zeros((1, 25), dtype=np.float32))
    r._grow_mlp_bank(max_slots=16)
    init_cap = int(r._W1.shape[0])
    init_gru_pack = int(r._gru_pack.shape[0])
    r._grow_mlp_bank(max_slots=init_cap + 10)
    print(f"After grow to {init_cap + 10}: _W1.shape[0]={r._W1.shape[0]}, _Hmem.shape[0]={r._Hmem.shape[0]}, _Wih.shape[0]={r._Wih.shape[0]}, _gru_pack.shape[0]={r._gru_pack.shape[0]} (initial={init_gru_pack})")

    # A07-005: Fill slot 0 in _gru_pack, _Hmem, _Wih, _Whh with 1.0, then trigger MLP token-mismatch cleanup on slot 0
    r._gru_pack[0].fill_(1.0)
    r._Hmem[0].fill_(1.0)
    r._Wih[0].fill_(1.0)
    r._Whh[0].fill_(1.0)
    g = Genome.random(random.Random(1))
    g.use_gru = False
    g.memory_dim = 0
    a = Agent(agent_id=10, genome=g, policy=MLPPolicy(27, 64, 7), energy=50.0, health=50.0)
    a.slot = 0
    a.slot_token = 99
    a._bank_token = 1  # mismatch -> triggers cleanup block
    r._bank_dirty_mlp = False  # take the token-mismatch override branch (lines 1067-1128)
    r._sync_bank_for_agents([a])
    print(
        f"After MLP slot-0 takeover: _gru_pack[0].abs().sum()={float(r._gru_pack[0].abs().sum()):.1f}, "
        f"_Hmem[0].abs().sum()={float(r._Hmem[0].abs().sum()):.1f}, "
        f"_Wih[0].abs().sum()={float(r._Wih[0].abs().sum()):.1f}, "
        f"_Whh[0].abs().sum()={float(r._Whh[0].abs().sum()):.1f}, "
        f"has _gru_Hmem={hasattr(r, '_gru_Hmem')}, has _gru_Wih={hasattr(r, '_gru_Wih')}, has _gru_Whh={hasattr(r, '_gru_Whh')}"
    )


def test_probe_action_probs_resume_bug() -> None:
    section("A07-006: _probe_action_probs partitions on agent.policy instead of genome.use_gru")
    sim_cfg = SimConfig()
    env_cfg = SimpleNamespace(view_radius=2, max_energy=100.0, start_health=100.0)
    r = _DummyRunner(sim_cfg=sim_cfg, env_cfg=env_cfg, obs_size=27, local_obs=np.zeros((1, 25), dtype=np.float32))
    g = Genome.random(random.Random(2))
    g.use_gru = True
    g.memory_dim = 16
    g.aggression_bias = 0.0
    g.action_temperature = 1.0
    # Put distinct biases in _mlp_pack (favors action 0) vs _gru_pack (favors action 3)
    with torch.no_grad():
        r._mlp_pack.zero_()
        r._mlp_pack[0, -7 + 0] = 5.0
        r._gru_pack.zero_()
        r._gru_pack[0, -7 + 3] = 5.0
        r._Hmem.zero_()
    # Agent right after resume: genome.use_gru=True, policy=None
    resumed = Agent(agent_id=2, genome=g, policy=None, energy=50.0, health=50.0)
    resumed.slot = 0
    resumed.slot_token = 5
    resumed._bank_token = 5
    resumed._gru_bank_token = 5
    probs = r._probe_action_probs([resumed])
    print(f"Resumed GRU agent (policy=None, genome.use_gru=True): argmax={int(np.argmax(probs[0]))} probs={np.round(probs[0], 4).tolist()}")
    # Compare with live GRU agent (policy attached)
    live = Agent(agent_id=2, genome=g, policy=GRUPolicy(27, 64, 7), energy=50.0, health=50.0)
    live.slot = 0
    live.slot_token = 5
    live._gru_bank_token = 5
    # Restore _gru_pack after live sync overwrites? Just inspect with _sync_gru_bank_for_agents patched
    r._sync_gru_bank_for_agents = lambda *a, **kw: None
    probs_live = r._probe_action_probs([live])
    print(f"Live GRU agent (policy=GRUPolicy, genome.use_gru=True): argmax={int(np.argmax(probs_live[0]))} probs={np.round(probs_live[0], 4).tolist()}")


def test_memory_masking_free_compute() -> None:
    section("A07-007: memory_dim=0 / ablate_memory=True keeps 64 GRU neurons active as feedforward head input")
    torch.manual_seed(123)
    N, O, H, A = 1, 27, 64, 7
    x = torch.ones(N, O)
    h_prev = torch.zeros(N, H)  # ablated / memory_dim = 0
    encW = torch.randn(N, H, O) * 0.2
    encb = torch.zeros(N, H)
    Wih = torch.randn(N, 3 * H, H) * 0.2
    bih = torch.zeros(N, 3 * H)
    Whh = torch.randn(N, 3 * H, H) * 0.2
    bhh = torch.zeros(N, 3 * H)
    headW = torch.randn(N, A, H) * 0.2
    headb = torch.zeros(N, A)
    logits, h_next_raw = forward_batched_gru(
        x=x, h_prev=h_prev, encW=encW, encb=encb, Wih=Wih, bih=bih, Whh=Whh, bhh=bhh, headW=headW, headb=headb
    )
    g = Genome.random(random.Random(3))
    g.use_gru = True
    g.memory_dim = 64
    env_cfg = SimpleNamespace(gru_cost_base=0.05, gru_cost_per_dim=0.002)
    sim_ablate = SimpleNamespace(ablate_memory=True)
    cost = memory_cost_components(g, env_cfg=env_cfg, sim_cfg=sim_ablate)
    eff_dim = effective_memory_dim_for_genome(g, sim_cfg=sim_ablate)
    print(f"ablate_memory=True: eff_dim={eff_dim}, charged_cost={cost['charged']}, h_prev_norm={float(h_prev.norm()):.4f}, h_next_raw_norm={float(h_next_raw.norm()):.4f}, logits_minus_headb_norm={float((logits - headb).norm()):.4f}")


def test_reproduction_biases_and_env_cfg_bug() -> None:
    section("A07-008: reproduction.py memory_dim tie bias, mut_rate=0 floor, sim_cfg.env_cfg")
    pairs = [(0, 8), (8, 16), (16, 32), (32, 64), (0, 16), (8, 32), (16, 64)]
    results = {}
    for a, b in pairs:
        g1 = Genome.random(random.Random(10))
        g2 = Genome.random(random.Random(11))
        g1.memory_dim, g2.memory_dim = a, b
        # Use mut_rate=0, rng returning 0.99 (above floor 0.002) so only snapping runs
        class _FixedRng:
            def random(self):
                return 0.99
            def choice(self, seq):
                return seq[0]
        child_dim = _inherit_memory_dim(g1, g2, _FixedRng(), 0.0)
        results[f"({a},{b})"] = child_dim
    print(f"Midpoint snap (mut_rate=0, draw=0.99): {results}")

    # Test mut_rate=0.0 still mutates with p=0.002
    g_zero_mut_hits = 0
    rng = random.Random(0)
    for _ in range(10000):
        if _mutate_memory_dim_step(16, rng, 0.0) != 16:
            g_zero_mut_hits += 1
    print(f"_mutate_memory_dim_step(16, rng, mut_rate=0.0) mutated {g_zero_mut_hits}/10000 times (expected ~20 due to 0.002 floor)")

    # Test SimConfig has no env_cfg attribute -> max_sensor_radius is None -> mutates past view_radius=1
    sc = SimConfig()
    sc.enable_evolvable_sensor_radius = True
    sc.sensor_radius_mutation_rate = 1.0
    print(f"hasattr(SimConfig(), 'env_cfg') = {hasattr(sc, 'env_cfg')}")
    g1 = Genome.random(random.Random(5))
    g2 = Genome.random(random.Random(6))
    g1.sensor_radius = 1
    g2.sensor_radius = 1
    saw_gt1 = False
    rng2 = random.Random(0)
    for _ in range(50):
        c = crossover_genome(g1, g2, rng2, sim_cfg=sc)
        if c.sensor_radius > 1:
            saw_gt1 = True
            print(f"crossover_genome allowed sensor_radius={c.sensor_radius} even with intended max view_radius=1")
            break
    if not saw_gt1:
        print("Did not observe sensor_radius > 1")


def test_genome_v2_memory_ladder_truncation() -> None:
    section("A07-010: genome_upgrade_v2 memory_allocation Q10 -> memory_dimension")
    counts = {d: 0 for d in RUNTIME_MEMORY_LADDER}
    for q in range(-1024, 1025):
        expr = GenomeUpgradeV2ExpressionV1(
            allele_products_q10=((0,) * 12, (0,) * 12),
            products_q10=(0,) * 12,
            phenotypes_q10=(0, 0, 0, 0, 0, 0, 0, 0, 0, q),
            expression_cost_q10=0,
            active_product_count=0,
            saturated_product_count=0,
            regulator_nodes_q10=(0, 0, 0, 0),
            epistatic_delta_q10=(0,) * 12,
            regulatory_cost_q10=0,
            active_regulator_count=0,
            active_regulatory_edge_count=0,
            developmental_stage="adult",
        )
        proj = project_runtime_traits_v1(expr)
        counts[proj.memory_dimension] += 1
    print(f"Exact distribution over all 2049 Q10 values [-1024, 1024]: {counts}")
    print(f"Fraction mapping to memory_dimension=64: {counts[64]}/2049 = {100.0 * counts[64] / 2049:.4f}%")


def test_wdl_dropout_row_correlation() -> None:
    section("A07-011: patch_world.py WDL dropout spatial hash row-correlation")
    cfg = SimpleNamespace(wdl_delayed_hazard_observation_dropout_rate=0.5, wdl_delayed_hazard_seed=12345)
    cue = np.ones((32, 32), dtype=np.float32)
    env = SimpleNamespace(cfg=cfg, patch_delayed_hazard_cue=cue, _wdl_seed=12345)
    out = _wdl_delayed_hazard_observation_cue_map(env)
    row_sums = out.sum(axis=1)
    uniform_rows = int(np.sum((row_sums == 0.0) | (row_sums == 32.0)))
    mixed_rows = 32 - uniform_rows
    print(f"32x32 grid, dropout=0.5, seed=12345: uniform rows (all-0 or all-32)={uniform_rows}/32, mixed rows={mixed_rows}/32, kept_total={int(out.sum())}/1024")
    # Repeat with different seeds to confirm generic behavior
    uniform_across = 0
    for s in range(100):
        env.cfg = SimpleNamespace(wdl_delayed_hazard_observation_dropout_rate=0.5, wdl_delayed_hazard_seed=s)
        o = _wdl_delayed_hazard_observation_cue_map(env)
        rs = o.sum(axis=1)
        uniform_across += int(np.sum((rs == 0.0) | (rs == 32.0)))
    print(f"Across 100 seeds (3200 rows): uniform rows={uniform_across}/3200 ({100.0 * uniform_across / 3200:.3f}%)")


def test_spawn_gru_ratchet() -> None:
    section("A07-009: evolution/population_pkg/spawn.py GRU one-way ratchet & MLP->GRU random init")
    from evolution.population_pkg.spawn import SpawnMixin as PopSpawnMixin

    class _DummySlots:
        def __init__(self):
            self.free_slots = [2, 3, 4]
            self.slot_tokens = [0] * 8

        def alloc(self):
            s = self.free_slots.pop(0)
            self.slot_tokens[s] += 1
            return s, self.slot_tokens[s]

    class _DummyPop(PopSpawnMixin):
        def __init__(self, sim_cfg):
            self.sim_cfg = sim_cfg
            self.env_cfg = SimpleNamespace(
                start_energy=50.0,
                start_health=100.0,
                max_energy=100.0,
                view_radius=2,
            )
            self.obs_size = 27
            self.next_id = 100
            self.rng = random.Random(42)
            self.np_rng = np.random.default_rng(42)
            self._slots = _DummySlots()
            self.agents = {}

    # Case 1: One parent is GRU, one is MLP, child_genome.memory_dim == 0 -> forced use_gru=True!
    sc = SimConfig()
    pop = _DummyPop(sc)
    g1 = Genome.random(random.Random(1))
    g1.use_gru = True
    g1.memory_dim = 8
    g2 = Genome.random(random.Random(2))
    g2.use_gru = False
    g2.memory_dim = 0
    p1 = Agent(agent_id=1, genome=g1, policy=GRUPolicy(27, 64, 7), energy=50.0, health=100.0)
    p2 = Agent(agent_id=2, genome=g2, policy=MLPPolicy(27, 64, 7), energy=50.0, health=100.0)
    # Try multiple births until child_genome.memory_dim snaps to 0 (actually midpoint(8,0)=4->0!)
    spec = pop.make_child_row_spec(p1, p2, child_energy=50.0)
    print(f"GRU(mem=8) x MLP(mem=0) -> child.memory_dim={spec.genome.memory_dim}, child.use_gru={spec.genome.use_gru}, policy_kind={spec.policy_kind}, source={spec.policy_source_kind}")
    # Case 2: MLP(mem=0) x MLP(mem=0) with mutated child_genome.memory_dim > 0 consumes global torch RNG
    g3 = Genome.random(random.Random(3))
    g3.use_gru = False
    g3.memory_dim = 8
    g4 = Genome.random(random.Random(4))
    g4.use_gru = False
    g4.memory_dim = 8
    p3 = Agent(agent_id=3, genome=g3, policy=MLPPolicy(27, 64, 7), energy=50.0, health=100.0)
    p4 = Agent(agent_id=4, genome=g4, policy=MLPPolicy(27, 64, 7), energy=50.0, health=100.0)
    torch_state_before = torch.get_rng_state().clone()
    spec2 = pop.make_child_row_spec(p3, p4, child_energy=50.0)
    torch_state_after = torch.get_rng_state()
    global_rng_moved = not torch.equal(torch_state_before, torch_state_after)
    print(f"MLP(mem=8) x MLP(mem=8) -> child.memory_dim={spec2.genome.memory_dim}, child.use_gru={spec2.genome.use_gru}, policy_kind={spec2.policy_kind}, global_torch_rng_advanced={global_rng_moved}")


def test_python_output_routing_rest_reference() -> None:
    section("A07-012 (Python reference side): structural_output_routing_v1 REST single-clip")
    modules = [
        {
            "module_id": "m0",
            "module_type": "generic",
            "module_instance_id": "inst_0",
            "homology_id": "hom_0",
            "params": {
                "output_routing": {
                    "schema_version": OUTPUT_ROUTING_SCHEMA_VERSION,
                    "registry_version": ACTION_SEMANTIC_REGISTRY_VERSION,
                    "bindings": [
                        {"semantic_id": "rest", "source_slot": "out", "gain": -0.5, "enabled": True}
                    ],
                }
            },
        }
    ]
    res = compile_agent_output_routing(
        modules=modules,
        outputs_by_instance_id={"inst_0": 1.0},
        legacy_rest_residual=0.20,
    )
    print(f"Python compile_agent_output_routing(legacy_rest=+0.20, explicit_rest=-0.50): residual[5]={float(res.residual[5]):.6f}")


if __name__ == "__main__":
    test_batched_actions_vs_k()
    test_perception_silent_noop_and_force_default()
    test_runner_bank_bugs()
    test_probe_action_probs_resume_bug()
    test_memory_masking_free_compute()
    test_reproduction_biases_and_env_cfg_bug()
    test_genome_v2_memory_ladder_truncation()
    test_wdl_dropout_row_correlation()
    test_spawn_gru_ratchet()
    test_python_output_routing_rest_reference()
