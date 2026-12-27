from __future__ import annotations

"""Report the ordinary Python refill candidate pool before actual parent draws."""

from typing import Dict, List, Set, Tuple
import time

from evolution.selection import EffectiveFitnessMixin, fitness as base_fitness


class SelectionMixin(EffectiveFitnessMixin):
    def _selection_and_behaviors(
        self,
        gen: int,
        alive_after: List,
        alive_id_set: Set[int],
        alive_end_ids: Set[int],
        buckets: Dict[str, float],
    ) -> Tuple[Set[int], Set[int]]:
        t0 = time.perf_counter()

        # Native and RECOMB72 boundaries own different selection laws. Keep
        # their pre-existing cohort metric separate from the Python refill plan.
        if (bool(getattr(self.sim_cfg, "recomb72_audit_enable", False))
                or bool(getattr(self.sim_cfg, "native_runtime_cxx26_scope_lock_enable", False))):
            eligible_ids = alive_id_set.intersection(alive_end_ids)
            eligible_agents = [a for a in alive_after if int(a.agent_id) in eligible_ids]
            ranked = sorted(eligible_agents, key=self._effective_fitness, reverse=True)
            selected_parents = ranked[:max(2, int(len(ranked) * self.pop_cfg.parent_fraction))]
            retained_ids = {int(a.agent_id) for a in selected_parents}
        else:
            ranked = self.pop._rank_agents_effective(alive_after)
            survivors, _, _ = self.pop._turnover_partition(ranked)
            eligible_agents, selected_parents = self.pop._refill_candidates(survivors)
            eligible_ids = {int(a.agent_id) for a in eligible_agents}
            retained_ids = {int(a.agent_id) for a in survivors} if len(survivors) >= 2 else set()
        selected_parent_ids: Set[int] = {int(a.agent_id) for a in selected_parents}

        buckets["selection"] = buckets.get("selection", 0.0) + (time.perf_counter() - t0)

        self._eligible_parent_agents_gen = list(eligible_agents)
        self._selected_parent_ids_gen = set(selected_parent_ids)
        self._selected_parent_agents_gen = list(selected_parents)

        for aid in list(self.behavior_logger._data.keys()):
            aid_i = int(aid)
            a = self.pop.agents.get(aid_i)

            if a is None:
                start_inj = float(self.behavior_logger.injury_start_for(aid_i, default=0.0))
                self.behavior_logger.set_outcomes(
                    agent_id=aid_i,
                    lifespan_steps=0,
                    energy_collected=0.0,
                    offspring=0,
                    attacks_made=0,
                    fitness=0.0,
                    alive_end=0,
                    eligible_for_selection=0,
                    kept_next=0,
                    injury_end=start_inj,
                )
                continue

            alive_end = int(aid_i in alive_end_ids)
            eligible = int(aid_i in eligible_ids)

            self.behavior_logger.set_outcomes(
                agent_id=aid_i,
                agent=a,
                lifespan_steps=int(getattr(a.stats, "survival_steps", 0)),
                energy_collected=float(getattr(a.stats, "energy_collected", 0.0)),
                offspring=int(getattr(a.stats, "offspring_count", 0)),
                attacks_made=int(getattr(a.stats, "attacks", 0)),
                fitness=base_fitness(a, offspring_weight=getattr(self.sim_cfg, "offspring_fitness_weight", 1.0)),
                alive_end=alive_end,
                eligible_for_selection=eligible,
                kept_next=int(aid_i in retained_ids),
                injury_end=float(getattr(a, "injury", 0.0)),
            )

        return eligible_ids, selected_parent_ids
