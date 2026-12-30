from __future__ import annotations

"""
simulation/runner_pkg/runner_ticks_recovery.py

Rest charge, recovery, and related tick-level bookkeeping.

Responsibilities:
- Maintain rest streak counters
- Apply optional "rest charge" energy drain beyond a free streak length
- Convert negative energy to health loss (if configured)
- Apply injury recovery when resting (if injury is enabled)
"""

import time

from perf.cxxrewrite4_upstream_resident import (
    resident_scalar_sync_fail_closed as cxxrewrite4_resident_scalar_sync_fail_closed,
    sync_agents_scalar_state as cxxrewrite4_sync_agents_scalar_state,
)
from .runner_ticks_common import ACT_REST, rest_recovery_amounts


class TickRecoveryMixin:
    def _apply_rest_and_recovery(self, alive, actions_np, rest_streaks, injury_recover_mult: float, deaths_this_gen: int, buckets=None):
        """
        Apply rest streak tracking and optional injury recovery.

        Args:
            alive: List of alive agents used this tick.
            actions_np: Numpy array of actions aligned to `alive`.
            rest_streaks: Dict[agent_id -> current rest streak].
            injury_recover_mult: Shock-scaled recovery multiplier.
            deaths_this_gen: current death count for this generation.
            buckets: Optional perf timing buckets dict.

        Returns:
            Updated deaths_this_gen.
        """
        t_rest0 = time.perf_counter()

        charge_enabled = bool(getattr(self.sim_cfg, "enable_rest_charge", True))
        if not charge_enabled and not getattr(self.env_cfg, "enable_injury", False):
            return deaths_this_gen

        free = int(getattr(self.sim_cfg, "rest_streak_free", 0))
        base = float(getattr(self.sim_cfg, "rest_charge_energy", 0.0))
        grow = float(getattr(self.sim_cfg, "rest_charge_growth", 0.0))

        deficit_to_health = float(getattr(self.sim_cfg, "rest_deficit_to_health", 1.0))
        charge_this_tick = 0.0
        deaths_before = deaths_this_gen
        mutated_agents = []

        for i, agent in enumerate(alive):
            if not agent.alive:
                continue
            a_id = int(agent.agent_id)

            if int(actions_np[i]) == ACT_REST:
                rest_streaks[a_id] = rest_streaks.get(a_id, 0) + 1
            else:
                rest_streaks[a_id] = 0

            agent.rest_streak = rest_streaks[a_id]

            if charge_enabled and rest_streaks[a_id] > free:
                over = rest_streaks[a_id] - free
                charge = base + grow * float(over - 1)
                charge_this_tick += charge
                agent.energy -= charge
                mutated_agents.append(agent)
                agent.stats.idle_charge_paid = float(getattr(agent.stats, "idle_charge_paid", 0.0)) + float(charge)

                if agent.energy < 0.0:
                    agent.health -= float(-agent.energy) * deficit_to_health
                    agent.energy = 0.0
                    if agent.health <= 0.0:
                        agent.alive = False
                        deaths_this_gen += 1
                        self.env.remove_agent(int(agent.agent_id))

            if agent.alive and agent.rest_streak > 0:
                recovery, scar_recovery = rest_recovery_amounts(self.env_cfg, agent.rest_streak, injury_recover_mult)
                if recovery > 0 and float(getattr(agent, "injury", 0.0)) > 0.0:
                    agent.injury = max(0.0, float(agent.injury) - recovery)
                    mutated_agents.append(agent)
                if scar_recovery > 0 and float(getattr(agent, "scar", 0.0)) > 0.0:
                    agent.scar = max(0.0, float(agent.scar) - scar_recovery)
                    mutated_agents.append(agent)

        # Agent stats accumulate over a lifetime. Counting them every tick
        # would include previous generations and repeatedly count old costs.
        self._idle_charge_total_gen = float(getattr(self, "_idle_charge_total_gen", 0.0)) + charge_this_tick
        self._idle_charge_deaths_gen = int(getattr(self, "_idle_charge_deaths_gen", 0)) + (
            deaths_this_gen - deaths_before
        )

        if isinstance(buckets, dict):
            buckets["rest_apply"] = buckets.get("rest_apply", 0.0) + (time.perf_counter() - t_rest0)

        try:
            cxxrewrite4_sync_agents_scalar_state(self, mutated_agents, stage="rest_recovery")
        except Exception:
            if cxxrewrite4_resident_scalar_sync_fail_closed(self.sim_cfg):
                raise

        return deaths_this_gen
