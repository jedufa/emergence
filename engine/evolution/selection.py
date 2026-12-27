from __future__ import annotations

from typing import List, Dict
import math


def fitness(agent, *, offspring_weight: float = 1.0) -> float:
    """
    Fitness v2: long-horizon, efficiency-aware.

    Core ideas:
    - Reproduction still wins, but with diminishing returns
    - Survival matters, but caps out
    - Energy efficiency > raw energy
    - Violence is only bad if it doesn't pay
    """

    s = agent.stats

    survival = float(s.survival_steps)         # ~0–150
    energy = float(s.energy_collected)         # ~0–150+
    offspring = float(s.offspring_count)       # usually 0–3
    attacks = float(s.attacks)                 # ~0–10

    # --- survival: valuable, but capped ---
    survival_score = min(survival, 120.0) * 0.05

    # --- reproduction: diminishing returns ---
    offspring_score = 0.0
    if offspring > 0:
        offspring_score += 180.0               # first child
    if offspring > 1:
        offspring_score += 120.0               # second
    if offspring > 2:
        offspring_score += 60.0 * (offspring - 2.0)

    # --- energy efficiency ---
    # reward energy *per step*, not just hoarding
    energy_eff = energy / max(1.0, survival)
    energy_score = energy_eff * 80.0

    # --- violence penalty (soft) ---
    attack_penalty = attacks * 2.5

    if not math.isfinite(offspring_weight) or offspring_weight < 0:
        raise ValueError("offspring_weight must be finite and nonnegative")
    score = survival_score + offspring_weight * offspring_score + energy_score - attack_penalty

    # -----------------------------
    # Early-life weighted component
    # -----------------------------
    # Selection pressure for "start good immediately" so inherited priors matter.
    # Computed from counters that only accumulate during the first K life steps.
    #
    # If K==0 (default), early_* counters stay 0 and this does nothing.
    # Weight comes from SimConfig, but we store it on stats (runner-side) so selection
    # stays decoupled from the runner/population wiring.
    w = float(getattr(s, "early_life_weight", 1.0))
    if not math.isfinite(w):
        w = 1.0

    early_surv = float(getattr(s, "early_survival_steps", 0.0))
    early_energy = float(getattr(s, "early_energy_collected", 0.0))
    early_inj = float(getattr(s, "early_injury_gained", 0.0))

    # Same "energy per step" idea, but restricted to early window.
    early_energy_eff = early_energy / max(1.0, early_surv)

    # Early component scale is intentionally modest so it nudges selection rather than hijacking it.
    early_component = (0.10 * early_surv) + (80.0 * early_energy_eff) - (10.0 * early_inj)

    score = score + w * early_component

    # small continuity bonus
    if getattr(agent, "alive", False):
        score += 10.0

    return float(score)


def _rank_with_cached_fitness(agents: List) -> List:
    if not agents:
        return []

    # Compute fitness ONCE per agent (sorting with a Python key recomputes constantly otherwise).
    scores: Dict[int, float] = {}
    for a in agents:
        scores[id(a)] = fitness(a)

    return sorted(agents, key=lambda a: scores[id(a)], reverse=True)


def select_top(agents: List, fraction: float) -> List:
    if not agents:
        return []
    ranked = _rank_with_cached_fitness(agents)
    k = max(1, int(len(ranked) * float(fraction)))
    return ranked[:k]


def rank_agents(agents: List) -> List:
    return _rank_with_cached_fitness(agents)


def _clamp(x: float, lo: float, hi: float) -> float:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


class EffectiveFitnessMixin:
    """Common scorer for ordinary Python turnover and its reporting preview."""

    def _assert_no_direct_chemistry_selection_scalar(self, st) -> None:
        if not bool(getattr(self.sim_cfg, "selection_forbid_chemistry_scalar", True)):
            return
        if st is None:
            return
        forbidden_exact = (
            "chemistry_score",
            "chemistry_fitness",
            "chemistry_scalar_reward",
            "chemistry_selection_bonus",
            "locality_score",
            "locality_fitness",
            "locality_scalar_reward",
            "locality_selection_bonus",
        )
        for k in forbidden_exact:
            if hasattr(st, k):
                raise RuntimeError(
                    "[DETERMINISM_VIOLATION]\n"
                    "code=DET_FORBIDDEN_CHEMISTRY_SELECTION_SCALAR\n"
                    f"context=selection_stats_field={k}\n"
                )
        # Harden against renamed aliases (e.g. chem_bonus_score) while allowing
        # chemistry telemetry fields that are not selection inputs.
        fields = tuple(getattr(st, "__dict__", {}).keys())
        allow_chem_telemetry = {
            "chemistry_action_cost_mult",
            "chemistry_observation_fidelity",
            "chemistry_observation_bias",
            "chemistry_repro_viability",
            "structural_locality_cost_total",
            "structural_locality_mean_distance",
            "structural_locality_max_distance",
        }
        score_like_tokens = ("score", "fitness", "reward", "bonus", "selection", "scalar", "rank", "utility")
        for k in fields:
            lk = str(k).lower()
            if lk in allow_chem_telemetry:
                continue
            chem_like = ("chem" in lk) or ("damage" in lk) or ("repair_reserve" in lk) or ("regulator" in lk)
            if chem_like and any(tok in lk for tok in score_like_tokens):
                raise RuntimeError(
                    "[DETERMINISM_VIOLATION]\n"
                    "code=DET_FORBIDDEN_CHEMISTRY_SELECTION_SCALAR\n"
                    f"context=selection_stats_field={k}\n"
                )

    # -----------------------------
    # Episode-0 terms (existing metrics only)
    # -----------------------------
    def _episode0_components(self, st) -> Dict[str, float]:
        """
        Compute separate episode-0 component terms using ONLY existing episode-0 metrics.

        Returns
        -------
        components : dict[str, float]
            Each component term is NEGATIVE (penalty-like).
            More negative = worse early instability.
            Keys:
              - "pred": prediction error component term
              - "jitter": drive jitter component term
              - "thrash": switches+oscillations thrash component term
              - "selfharm": self-harm component term
              - "combined": legacy combined term (weighted sum of normalized components)
        """
        if st is None:
            return {"pred": 0.0, "jitter": 0.0, "thrash": 0.0, "selfharm": 0.0, "combined": 0.0}

        k0 = int(getattr(self.sim_cfg, "episode0_k", 20))
        k0 = max(1, k0)

        age = int(getattr(st, "survival_steps", 0))
        ep0_steps = max(1, min(k0, age))

        # 1) pred error mean in ep0
        ep0_sum = float(getattr(st, "episode0_pred_err_sum", 0.0))
        ep0_n = int(getattr(st, "episode0_pred_err_count", 0))
        ep0_pred_mean = ep0_sum / max(1.0, float(ep0_n))

        # 2) drive jitter mean in ep0
        ep0_drive_jitter_sum = float(getattr(st, "episode0_drive_jitter_sum", 0.0))
        ep0_drive_jitter_mean = ep0_drive_jitter_sum / float(ep0_steps)

        # 3) thrashing rate in ep0
        ep0_switches = float(getattr(st, "episode0_switches", 0.0))
        ep0_osc = float(getattr(st, "episode0_oscillations", 0.0))
        ep0_thrash_rate = (ep0_switches + ep0_osc) / float(ep0_steps)

        # 4) self-harm rate in ep0
        ep0_selfharm = float(getattr(st, "episode0_selfharm_events", 0.0))
        ep0_selfharm_rate = ep0_selfharm / float(ep0_steps)

        # Caps for normalization
        pred_cap = float(getattr(self.sim_cfg, "episode0_pred_err_cap", 5.0))
        jitter_cap = float(getattr(self.sim_cfg, "episode0_drive_jitter_cap", 5.0))
        thrash_cap = float(getattr(self.sim_cfg, "episode0_thrashing_rate_cap", 1.0))
        selfharm_cap = float(getattr(self.sim_cfg, "episode0_selfharm_rate_cap", 0.25))

        pred_n = _clamp(ep0_pred_mean / max(1e-9, pred_cap), 0.0, 1.0)
        if bool(getattr(self.sim_cfg, "disable_prediction_error_selection_pressure", False)):
            pred_n = 0.0
        jitter_n = _clamp(ep0_drive_jitter_mean / max(1e-9, jitter_cap), 0.0, 1.0)
        thrash_n = _clamp(ep0_thrash_rate / max(1e-9, thrash_cap), 0.0, 1.0)
        selfharm_n = _clamp(ep0_selfharm_rate / max(1e-9, selfharm_cap), 0.0, 1.0)

        # Component terms: negative penalties
        pred_term = -float(pred_n)
        jitter_term = -float(jitter_n)
        thrash_term = -float(thrash_n)
        selfharm_term = -float(selfharm_n)

        # Legacy combined term: weighted sum of normalized components (still negative)
        w_pred = float(getattr(self.sim_cfg, "episode0_pred_err_weight", 1.0))
        w_jit = float(getattr(self.sim_cfg, "episode0_drive_jitter_weight", 1.0))
        w_thr = float(getattr(self.sim_cfg, "episode0_thrashing_weight", 1.0))
        w_sh = float(getattr(self.sim_cfg, "episode0_selfharm_weight", 3.0))
        combined = -float((w_pred * pred_n) + (w_jit * jitter_n) + (w_thr * thrash_n) + (w_sh * selfharm_n))

        # Store breakdown on stats (no new logging required, but useful if you inspect objects)
        try:
            st.ep0_steps = int(ep0_steps)
            st.ep0_pred_mean = float(ep0_pred_mean)
            st.ep0_drive_jitter_mean = float(ep0_drive_jitter_mean)
            st.ep0_thrash_rate = float(ep0_thrash_rate)
            st.ep0_selfharm_rate = float(ep0_selfharm_rate)

            st.ep0_pred_term = float(pred_term)
            st.ep0_jitter_term = float(jitter_term)
            st.ep0_thrash_term = float(thrash_term)
            st.ep0_selfharm_term = float(selfharm_term)
            st.ep0_term = float(combined)
        except Exception:
            pass

        return {
            "pred": float(pred_term),
            "jitter": float(jitter_term),
            "thrash": float(thrash_term),
            "selfharm": float(selfharm_term),
            "combined": float(combined),
        }

    def _use_split_episode0(self) -> bool:
        """Split mode is active if any split knob is non-zero."""
        w_pred = float(getattr(self.sim_cfg, "episode0_pred_err_fitness_weight", 0.0))
        w_thr = float(getattr(self.sim_cfg, "episode0_thrashing_fitness_weight", 0.0))
        w_jit = float(getattr(self.sim_cfg, "episode0_drive_jitter_fitness_weight", 0.0))
        w_sh = float(getattr(self.sim_cfg, "episode0_selfharm_fitness_weight", 0.0))
        return (w_pred != 0.0) or (w_thr != 0.0) or (w_jit != 0.0) or (w_sh != 0.0)

    def _episode0_selection_adjustment(self, st) -> float:
        """
        Returns the total episode-0 adjustment to add to base fitness for selection.
        Keeps backward compatibility with legacy combined knob.
        """
        if st is None:
            return 0.0

        comps = self._episode0_components(st)

        if self._use_split_episode0():
            w_pred = float(getattr(self.sim_cfg, "episode0_pred_err_fitness_weight", 0.0))
            if bool(getattr(self.sim_cfg, "disable_prediction_error_selection_pressure", False)):
                w_pred = 0.0
            w_thr = float(getattr(self.sim_cfg, "episode0_thrashing_fitness_weight", 0.0))
            w_jit = float(getattr(self.sim_cfg, "episode0_drive_jitter_fitness_weight", 0.0))
            w_sh = float(getattr(self.sim_cfg, "episode0_selfharm_fitness_weight", 0.0))

            adj = (w_pred * comps["pred"]) + (w_thr * comps["thrash"]) + (w_jit * comps["jitter"]) + (w_sh * comps["selfharm"])
        else:
            w = float(getattr(self.sim_cfg, "episode0_fitness_weight", 0.0))
            if w == 0.0:
                return 0.0
            adj = w * comps["combined"]

        try:
            st.effective_fitness_ep0_component = float(adj)
        except Exception:
            pass

        return float(adj)

    # -----------------------------
    # Effective fitness for selection
    # -----------------------------
    def _effective_fitness(self, a) -> float:
        """Effective fitness = base fitness + (optional episode-0 selection adjustment) - legacy coherence penalties."""
        f = float(fitness(a, offspring_weight=getattr(self.sim_cfg, "offspring_fitness_weight", 1.0)))

        st = getattr(a, "stats", None)
        if st is None:
            return f
        self._assert_no_direct_chemistry_selection_scalar(st)

        # (1) Episode-0 selection pressure (split or legacy)
        f_eff = f + self._episode0_selection_adjustment(st)

        # (2) Legacy coherence penalties (unchanged)
        thrash_w = float(getattr(self.sim_cfg, "coherence_thrashing_weight", 0.15))
        drive_w = float(getattr(self.sim_cfg, "coherence_drive_jitter_weight",
                                getattr(self.sim_cfg, "coherence_drive_volatility_weight", 0.08)))
        selfharm_w = float(getattr(self.sim_cfg, "coherence_selfharm_weight", 3.0))
        pred_w = float(getattr(self.sim_cfg, "coherence_pred_err_weight", 1.25))

        reset_w = float(getattr(self.sim_cfg, "coherence_reset_shock_weight", 0.35))
        ep0_pred_w = float(getattr(self.sim_cfg, "coherence_episode0_pred_err_weight", 0.75))
        if bool(getattr(self.sim_cfg, "disable_prediction_error_selection_pressure", False)):
            pred_w = 0.0
            ep0_pred_w = 0.0

        switches = float(getattr(st, "action_switches", 0))
        osc = float(getattr(st, "action_oscillations", 0))
        thrash = 0.5 * switches + 1.0 * osc

        drive_vol = float(getattr(st, "drive_jitter", getattr(st, "drive_volatility", 0.0)))
        selfharm = float(getattr(st, "selfharm_events", 0))

        pe_sum = float(getattr(st, "pred_err_sum", 0.0))
        pe_n = float(getattr(st, "pred_err_count", 0))
        pred_err_mean = pe_sum / max(1.0, pe_n)

        reset_shock = float(getattr(st, "birth_reset_shock", 0.0))

        ep0_sum = float(getattr(st, "episode0_pred_err_sum", 0.0))
        ep0_n = float(getattr(st, "episode0_pred_err_count", 0))
        ep0_pred_mean = ep0_sum / max(1.0, ep0_n)

        legacy_penalty = (
            thrash_w * thrash
            + drive_w * drive_vol
            + selfharm_w * selfharm
            + pred_w * pred_err_mean
            + reset_w * reset_shock
            + ep0_pred_w * ep0_pred_mean
        )


        # (3) Option C: Late-life predictive coherence pressure (analysis-clean)
        # Apply a weak scalar penalty ONLY after first successful reproduction.
        late_enable = bool(getattr(self.sim_cfg, "late_pred_cost_enable", False))
        late_w = float(getattr(self.sim_cfg, "late_pred_cost_weight", 0.0))

        late_mean = 0.0
        late_cost = 0.0
        try:
            lsum = float(getattr(st, "late_pred_err_sum", 0.0))
            lcount = int(getattr(st, "late_pred_err_count", 0))
            if lcount > 0:
                late_mean = float(lsum) / float(lcount)
        except Exception:
            late_mean = 0.0

        if bool(getattr(self.sim_cfg, "disable_prediction_error_selection_pressure", False)):
            late_enable = False

        if late_enable and (late_w > 0.0) and (late_mean > 0.0):
            late_cost = float(late_w) * float(late_mean)
        else:
            late_cost = 0.0

        eff = float(f_eff - legacy_penalty - late_cost)
        if eff < 0.0:
            eff = 0.0
        try:
            st.coh_thrash = float(thrash)
            st.coh_drive_jitter = float(drive_vol)
            st.coh_selfharm = float(selfharm)
            st.coh_pred_err_mean = float(pred_err_mean)
            st.coh_reset_shock = float(reset_shock)
            st.coh_ep0_pred_err_mean = float(ep0_pred_mean)

            # Option C caches
            st.late_pred_err_mean = float(late_mean)
            st.late_pred_cost = float(late_cost)

            st.coh_penalty_total = float(legacy_penalty)
            st.effective_fitness = float(eff)
            st.effective_fitness_base = float(f)
        except Exception:
            pass

        return float(eff)
