from __future__ import annotations

import hashlib
import struct
import sys
import types
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from emergence_contracts.exact_natural_source_state import (
    full_genome_state_id_v1,
    tracked_genotype_state_id_v1,
)
from engine.simulation.runner_pkg.runner_ticks_chemistry import (
    TickChemistryMixin,
)
from engine.simulation.runner_pkg.runner_ticks_identity_drift import (
    TickIdentityDriftMixin,
)
from engine.simulation.runner_pkg.runner_ticks_recovery import (
    TickRecoveryMixin,
)


def make_genome(traits: list[int]) -> bytes:
    assert len(traits) == 32
    return struct.Struct("<224b32h").pack(*([0] * 224), *traits)


def demo_tracked_genotype_bug() -> None:
    print("=== 1. tracked_genotype_state_id_v1 64B int16_le mis-indexing ===")
    base = [0] * 32
    hap1_l0 = [0] * 32
    hap1_l0[16] = 0x1234
    hap0_l0_hi = [0] * 32
    hap0_l0_hi[0] = 0x0100
    hap0_l8_lo = [0] * 32
    hap0_l8_lo[8] = 0x007F

    cases = [
        ("base", make_genome(base)),
        ("hap1_locus0_changed", make_genome(hap1_l0)),
        ("hap0_locus0_high_byte_changed", make_genome(hap0_l0_hi)),
        ("untracked_hap0_locus8_low_byte_changed", make_genome(hap0_l8_lo)),
    ]
    ids = {}
    fulls = {}
    for name, g in cases:
        fid = full_genome_state_id_v1(g)
        tid = tracked_genotype_state_id_v1(g, policy_loci=[], trait_loci=[0])
        fulls[name] = fid
        ids[name] = tid
        print(f"  {name}: full={fid} tracked={tid}")
    print(f"  base==hap1_locus0? {ids['base'] == ids['hap1_locus0_changed']} (EXPECTED: False)")
    print(f"  base==hap0_locus0_hibyte? {ids['base'] == ids['hap0_locus0_high_byte_changed']} (EXPECTED: False)")
    print(f"  base==untracked_hap0_locus8? {ids['base'] == ids['untracked_hap0_locus8_low_byte_changed']} (EXPECTED: True)")


def demo_idle_charge_double_counting() -> None:
    print("=== 2. runner_ticks_recovery._idle_charge_total_gen cumulative double-counting ===")

    class FakeEnv:
        def remove_agent(self, _aid: int) -> None:
            pass

    class FakeRecovery(TickRecoveryMixin):
        def __init__(self) -> None:
            self.env_cfg = types.SimpleNamespace(
                enable_rest_charge=True,
                enable_injury=False,
                deficit_energy_to_health=0.0,
            )
            self.sim_cfg = types.SimpleNamespace(
                rest_streak_free=0,
                rest_charge_energy=1.0,
                rest_charge_growth=0.0,
                rest_deficit_to_health=1.0,
            )
            self.env = FakeEnv()
            self._idle_charge_total_gen = 0.0
            self._idle_charge_deaths_gen = 0

    agent = types.SimpleNamespace(
        agent_id=1,
        alive=True,
        energy=10.0,
        health=10.0,
        rest_streak=0,
        stats=types.SimpleNamespace(idle_charge_paid=0.0),
    )
    runner = FakeRecovery()
    rest_streaks: dict[int, int] = {}
    # Agent rests on tick 0 (pays 1.0 idle charge, cumulative idle_charge_paid=1.0),
    # then acts normally (action 0) on ticks 1..3 (pays 0.0 new idle charge).
    for tick, act in enumerate((5, 0, 0, 0)):
        runner._apply_rest_and_recovery(
            [agent],
            actions_np=np.array([act], dtype=np.int32),
            rest_streaks=rest_streaks,
            injury_recover_mult=1.0,
            deaths_this_gen=0,
        )
    print(
        f"  agent.stats.idle_charge_paid={agent.stats.idle_charge_paid} "
        f"runner._idle_charge_total_gen={runner._idle_charge_total_gen} (EXPECTED: 1.0)"
    )


def demo_chemistry_rng_double_consumption() -> None:
    print("=== 3. runner_ticks_chemistry RNG double-consumption on fallback ===")

    class CountingRng:
        def __init__(self) -> None:
            self.draws = 0
            self.rng = np.random.default_rng(123)

        def normal(self, loc: float, scale: float, size: tuple[int, int]):
            n = int(size[0]) * int(size[1])
            self.draws += n
            return self.rng.normal(loc, scale, size=size)

    class FakeRngManager:
        def __init__(self) -> None:
            self.policy_np = CountingRng()
            self.scopes: list[tuple[str, int]] = []

        def expected_delta_for_boundary(self, name: str, ctx: dict):
            return int(ctx["chemistry_draws"])

        def budget_scope(self, name: str, expected_delta: int):
            self.scopes.append((name, expected_delta))
            class _CM:
                def __enter__(self_inner):
                    return self_inner
                def __exit__(self_inner, *args):
                    return False
            return _CM()

    class FakeChemistry(TickChemistryMixin):
        def __init__(self) -> None:
            self.sim_cfg = types.SimpleNamespace(
                cxxrewrite_resident_generation_chemistry_arrays_enable=True,
                cxxrewrite_resident_generation_runner_fail_closed=False,
            )
            self.rng_manager = FakeRngManager()
            self._chemistry_state = np.zeros((1, 4), dtype=np.float32)
            self._chemistry_slot_token = np.zeros((1,), dtype=np.int32)

        def _ensure_chemistry_arrays(self, required_slots: int = 1) -> None:
            pass

        def _sync_chemistry_slot(self, _a) -> bool:
            return False  # Trigger fallback AFTER consuming 2*n draws!

    agent = types.SimpleNamespace(
        alive=True,
        slot=0,
        slot_token=1,
        energy=1.0,
        max_energy_norm=1.0,
        health=1.0,
        start_health_norm=1.0,
        injury=0.0,
        drives=np.zeros((4,), dtype=np.float32),
        chemistry=np.zeros((4,), dtype=np.float32),
        chemistry_cfg=None,
    )
    runner = FakeChemistry()
    runner._update_chemistry_state([agent], tick_index=0)
    print(
        f"  alive=1 total_normal_draws={runner.rng_manager.policy_np.draws} "
        f"(EXPECTED: 2) scopes={runner.rng_manager.scopes}"
    )


def demo_identity_drift_alpha_zero() -> None:
    print("=== 4. runner_ticks_identity_drift alpha=0.0 overwrites EMA with drift ===")

    class FakeDrift(TickIdentityDriftMixin):
        def __init__(self) -> None:
            self.sim_cfg = types.SimpleNamespace(
                identity_drift_enable=True,
                episode0_k=1,
                identity_probe_every_k=1,
                identity_drift_start_step=1,
                identity_drift_ema_alpha=0.0,
                identity_drift_scale=0.10,
            )
            self._pred_tick = 1
            self._idprobe_baseline_probs = np.array([[1.0, 0.0]], dtype=np.float32)
            self._idprobe_baseline_token = np.array([1], dtype=np.int32)
            self._idprobe_drift_ema = np.array([0.5], dtype=np.float32)

        def _ensure_identity_arrays(self) -> None:
            pass

        def _probe_action_probs(self, agents):
            return np.array([[0.0, 1.0] for _ in agents], dtype=np.float32)

    agent = types.SimpleNamespace(
        slot=0,
        slot_token=1,
        stats=types.SimpleNamespace(survival_steps=5, identity_drift_ema=0.5),
    )
    runner = FakeDrift()
    runner._update_identity_drift([agent])
    print(
        f"  prev_ema=0.5 alpha=0.0 drift=1.0 => new_ema={float(runner._idprobe_drift_ema[0])} "
        f"(EXPECTED with standard EMA: 0.5)"
    )


if __name__ == "__main__":
    demo_tracked_genotype_bug()
    demo_idle_charge_double_counting()
    demo_chemistry_rng_double_consumption()
    demo_identity_drift_alpha_zero()
