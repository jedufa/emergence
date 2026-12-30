from __future__ import annotations

"""
simulation/runner_pkg/rest.py

Rest mechanics:
- Anti-idling rest charge
- Injury and scar recovery (gated by rest streak)

Note:
Internal drives are updated in steps.py after env stepping. Rest still affects
physiology (energy/health/injury/scar), which then shapes drives next step.
"""

from typing import Tuple

from .runner_ticks_common import rest_recovery_amounts


class RestMixin:
    def _apply_rest_charge(self, agent, rest_streak: int) -> Tuple[float, bool]:
        """
        Apply "rest charge" (anti-idling mechanic):
        - After rest_streak_free consecutive REST steps, we charge extra energy *cost*.
        - If energy goes below 0, convert deficit to health damage (rest_deficit_to_health * deficit).
        Returns: (charge_applied, died)
        """
        if not getattr(self.sim_cfg, "enable_rest_charge", True):
            return 0.0, False

        free = int(getattr(self.sim_cfg, "rest_streak_free", 0))
        if rest_streak <= free:
            return 0.0, False

        over = rest_streak - free  # how many steps beyond free limit

        base = float(getattr(self.sim_cfg, "rest_charge_energy", 0.0))
        growth = float(getattr(self.sim_cfg, "rest_charge_growth", 0.0))

        charge = base + growth * float(over - 1)

        agent.energy -= charge
        died = False

        if agent.energy < 0.0:
            deficit = -agent.energy
            agent.energy = 0.0

            mult = float(getattr(self.sim_cfg, "rest_deficit_to_health", 1.0))
            agent.health -= mult * deficit

        if agent.health <= 0.0:
            died = True

        return float(charge), died

    def _maybe_apply_injury_recovery(self, agent, rest_streak: int, injury_recover_mult: float) -> None:
        """
        Injury recovery:
        - Only if env_cfg.enable_injury and agent has 'injury'
        - Only after rest streak reaches env_cfg.injury_recover_requires_streak
        - Recovery amount = injury_recover_per_rest_step * max(0, injury_recover_mult)

        Scar recovery (chronic injury):
        - Very slow
        - Requires longer rest streak (scar_recover_requires_streak)
        """
        injury, scar = rest_recovery_amounts(self.env_cfg, rest_streak, injury_recover_mult)
        if injury > 0.0 and hasattr(agent, "injury"):
            agent.injury = max(0.0, float(agent.injury) - injury)
        if scar > 0.0 and hasattr(agent, "scar"):
            agent.scar = max(0.0, float(agent.scar) - scar)
