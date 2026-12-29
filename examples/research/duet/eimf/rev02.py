"""REV-02 signed-marker measurement, 3-layer separation, and shortcut calibration.

Integrates ``signed_schedule.py`` (``v2_schedule``, ``audit_leakage``) with
exact W32 <= 6-row controller mechanics, separating:
  (a) ``computational``: controlled polarity logits and disposable probes
  (b) ``native_seven_action``: actual 16-feature W32 scores and tie-breaking
  (c) ``embodied``: energy, health, movement, upkeep, exposure, and survival

CRITICAL INPUT SEPARATION (Item 5):
  The bilinear input ``x = 127 * cue * obs_fb`` does NOT exist in native W32 /
  ``mem::Net`` controller inputs. In ``experience/cuda/overlay.hpp``,
  ``mem::Net::step(x)`` receives end-of-tick energy
  (``field<std::int16_t>(row, kEnergyOffset)[j]``), and in
  ``engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu``,
  ``controller_action`` populates ``features[8] = clamp_i8(scent[site] / 4 - 16)``.
  Accordingly, ``calibrate()`` separates:
    - ``native_controller_inputs`` (``externally_supplied_computation=False``)
    - ``externally_supplied_signed_evidence``
      (``externally_supplied_computation=True``,
      ``external_computation="x = 127 * cue * obs_fb"``)

Evolving controllers are strictly constrained to ``1 <= rows <= 6`` with zero
hidden layers and zero external tables. The 96-byte D2 state-table adaptive
reference from ``controller.hpp`` is isolated and tagged
``diagnostic_reference_only=True``. Immediate binary reversal on a fixed-slope
legacy linear readout is preserved as an explicit negative control
(``negative_control_fixed_slope_impossible``).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from random import Random
import time

from . import evidence
from . import signed_schedule as sched
from . import sixrow_accessibility as sa
from . import yield_bounds
from .records import digest, integer, require

SCHEMA = "eimf.rev02.signed-marker.v1"
REPO_ROOT = Path(__file__).resolve().parents[4]
NATIVE_W32_PATH = REPO_ROOT / "engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu"
NATIVE_OVERLAY_PATH = REPO_ROOT / "examples/research/duet/experience/cuda/overlay.hpp"
EXTERNAL_SIGNED_COMPUTATION = "x = 127 * cue * obs_fb"
MAX_ROWS = sa.MAX_ROWS
REST = 0
MOVE_ACTIONS = (1, 2, 3, 4)
GATHER = 5
OTHER = 6
GAIN = 96
EVIDENCE_SCALE = 127  # strictly inside W32 [-127, 127] native feature range
MIN_INFORMATIVE_POST_SWITCH = 10

SHORTCUT_STRATEGIES = (
    "always_gather",
    "constant_action",
    "fixed_cue",
    "state_zero_bias",
    "last_outcome",
    "lag_one_parity",
    "meal_parity",
    "packet_timer",
    "toggle_on_blank",
    "age_phase",
    "local_patch_avoidance",
)
POSITIVE_STRATEGIES = (
    "sixrow_known_positive",
    "diagnostic_reference_only_state_table",
)
ALL_STRATEGIES = SHORTCUT_STRATEGIES + POSITIVE_STRATEGIES

FEEDBACK_ARMS = ("informative", "unrelated", "scrambled", "omitted")
PARITY_GAP_PAIRS = ((8, 12), (8, 19), (11, 12), (19, 47))


# ---------------------------------------------------------------------------
# Controller specs (strict <=6-row positive vs diagnostic-only reference)
# ---------------------------------------------------------------------------

def sixrow_known_positive() -> dict:
    """1-row (<=6) W32 self-loop signed-evidence integrator (EXTERNAL preprocessing input)."""
    first = [0] * sa.OFFSETS[1]
    first[0] = 1   # sensory weight (+1) on EXTERNAL signed evidence x = 127 * cue * obs_fb
    first[7] = 1   # gather (action 5) motor weight (+1)
    first[9] = 1   # recurrent self-link (+1; requires j <= i, NOT strict j < i DAG)
    second = [0] * sa.OFFSETS[1]
    rows = sa.enforce_sixrow([first, second])
    require(rows == 1 and rows <= MAX_ROWS, "known positive must satisfy 1 <= rows <= 6")
    return dict(
        name="sixrow_known_positive",
        rows=rows,
        max_rows=MAX_ROWS,
        zero_hidden_layers=True,
        zero_external_tables=True,
        diagnostic_reference_only=False,
        inside_evolving_population=True,
        input_mode="external_signed_evidence",
        externally_supplied_computation=True,
        external_computation=EXTERNAL_SIGNED_COMPUTATION,
        native_controller_input=False,
        self_connections_required=True,
        representable_in_strict_dag=False,
        gain=GAIN,
        input_scale=EVIDENCE_SCALE,
        strands=[first, second],
    )


def verify_native_input_absence() -> dict:
    """Verify directly from native W32 / mem::Net source that cue*obs_fb does NOT exist."""
    overlay_text = NATIVE_OVERLAY_PATH.read_text(encoding="utf-8")
    w32_text = NATIVE_W32_PATH.read_text(encoding="utf-8")
    # Locate the remember() body in overlay.hpp.
    rem_start = overlay_text.index("inline void remember(")
    rem_body = overlay_text[rem_start:]
    has_energy_input = "field<std::int16_t>(row,kEnergyOffset)[j];" in rem_body and "a.net.step(x);" in rem_body
    overlay_has_bilinear = any(
        tok in overlay_text
        for tok in ("obs_fb", "cue * obs", "cue*obs", "127 * cue", "127*cue")
    )
    # Locate controller_action() body in full_evolution_v2.cu.
    ca_start = w32_text.index("int controller_action(")
    ca_end = w32_text.index("return selected;", ca_start)
    ca_body = w32_text[ca_start:ca_end]
    has_scent_feat8 = "features[8] = clamp_i8(static_cast<int>(scent[site]) / 4 - 16);" in ca_body
    ca_has_bilinear = any(
        tok in ca_body
        for tok in ("obs_fb", "obs_feedback", "cue * obs", "cue*obs", "127 * cue", "127*cue", "16 * cue")
    )
    require(has_energy_input and not overlay_has_bilinear, "unexpected overlay.hpp mem::Net input")
    require(has_scent_feat8 and not ca_has_bilinear, "unexpected full_evolution_v2.cu controller_action input")
    return dict(
        verified_from_source=True,
        overlay_source="examples/research/duet/experience/cuda/overlay.hpp",
        native_w32_source="engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu",
        native_mem_net_input="end-of-tick energy (field<std::int16_t>(row,kEnergyOffset)[j])",
        native_feature_8="clamp_i8(scent[site] / 4 - 16)",
        signed_harvest_multiplied_by_cue_in_native=False,
        bilinear_cue_obs_fb_present_in_native=False,
        feature_8_overwritten_with_cue_in_native=False,
        external_preprocessing_formula=EXTERNAL_SIGNED_COMPUTATION,
    )


def native_energy_diff_2row_positive() -> dict:
    """2-row (<=6) strict j < i energy-difference comparator on native energy input."""
    first = [0] * sa.OFFSETS[2]
    first[0] = 1                               # row 0: sense = +1 (stores prior tick energy)
    first[sa.OFFSETS[1] + 0] = 1               # row 1: sense = +1 (adds current tick energy)
    first[sa.OFFSETS[1] + 2 + GATHER] = 1      # row 1: gather motor weight = +1
    first[sa.OFFSETS[1] + 9 + 0] = -1          # row 1: edge(1, 0) = -1 (subtracts prior energy)
    second = [0] * sa.OFFSETS[2]
    rows = sa.enforce_sixrow([first, second])
    # Strictly lower-triangular check: diagonal links (row 0 idx 9, row 1 idx 21) are both 0.
    require(rows == 2 and first[9] == 0 and first[sa.OFFSETS[1] + 9 + 2] == 0,
            "2-row native energy-diff comparator must be strictly lower-triangular (j < i)")
    return dict(
        name="native_energy_diff_2row_positive",
        rows=rows,
        max_rows=MAX_ROWS,
        zero_hidden_layers=True,
        zero_external_tables=True,
        input_mode="native_energy",
        externally_supplied_computation=False,
        native_controller_input=True,
        self_connections_required=False,
        representable_in_strict_dag=True,
        gain=GAIN,
        strands=[first, second],
    )


def evaluate_native_controller_inputs() -> dict:
    """Evaluate native-input-only positive controls (zero external cue*obs_fb)."""
    src_check = verify_native_input_absence()
    spec = native_energy_diff_2row_positive()
    rows, genes = sa.decode_summed_genes(spec["strands"])
    require(rows == 2, "expected 2-row native positive control")
    pol = native_policy_weights(slope=0, other_bias=-32)

    # Energy trajectory: init(50), gain(57), flat(57), loss(52).
    # Uses actual native W32 feature[0]=32 bias + zeroed feature[8] cue override.
    seq = [50, 57, 57, 52]
    labels = ["init", "energy_gain", "energy_flat", "energy_loss"]
    h = [0, 0]
    steps_out = []
    for e_val, lbl in zip(seq, labels):
        h = sa.step_hidden(genes, h, e_val)
        feats = native_features(0, energy=e_val)
        offsets = sa.motor_offsets(genes, h, gain=GAIN)
        scores = [sum(feats[f] * pol[16 * a + f] for f in range(16)) + offsets[a] for a in range(7)]
        steps_out.append(dict(label=lbl, energy=e_val, state=h[:], gather_offset=offsets[GATHER], action=sa.winner(scores)))
    actions = [s["action"] for s in steps_out]
    require(actions == [GATHER, GATHER, REST, REST], f"unexpected native 2-row energy-diff actions: {actions}")

    # Lag-7 counterfactual check: strictly j < i (2 rows) must have ZERO lag-7 sensitivity.
    def _run_energy_seq(g: list[int], n_rows: int, es: list[int]) -> list[int]:
        st = [0] * n_rows
        for ev in es:
            st = sa.step_hidden(g, st, ev)
        return st

    seq_a = [21, 27, 27, 25, 25, 23, 23]
    seq_b = [27, 27, 27, 25, 25, 23, 23]  # replaces 7th most recent reading with 6th
    dag_a = _run_energy_seq(genes, 2, seq_a)
    dag_b = _run_energy_seq(genes, 2, seq_b)
    require(dag_a == dag_b, "strict j < i 2-row net must have zero lag-7 sensitivity")

    # Separate 1-row j <= i diagonal-loop native-energy lag-7 witness (self_connections_required=True).
    loop_first = [1, 0, 0, 0, 0, 0, 0, 1, 0, -1]
    loop_second = [0] * sa.OFFSETS[1]
    _, loop_genes = sa.decode_summed_genes([loop_first, loop_second])
    loop_a = _run_energy_seq(loop_genes, 1, seq_a)
    loop_b = _run_energy_seq(loop_genes, 1, seq_b)
    require(loop_a != loop_b, "diagonal-loop lag-7 witness must distinguish reading 7 from reading 6")

    return dict(
        input_mode="native_energy",
        externally_supplied_computation=False,
        native_input_verification=src_check,
        positive_control_strict_dag=dict(
            name=spec["name"],
            rows=rows,
            self_connections_required=False,
            representable_in_strict_dag=True,
            passed=True,
            steps=steps_out,
            lag7_counterfactual_delta=0,
            strands_sha256=digest(spec["strands"]),
        ),
        diagonal_loop_lag7_witness=dict(
            name="native_energy_lag7_selfloop_1row",
            rows=1,
            self_connections_required=True,
            representable_in_strict_dag=False,
            externally_supplied_computation=False,
            native_controller_input=True,
            sequence_actual=seq_a,
            sequence_lag7_replaced=seq_b,
            state_actual=loop_a,
            state_replaced=loop_b,
            lag7_counterfactual_delta=abs(loop_a[0] - loop_b[0]),
            strands_sha256=digest([loop_first, loop_second]),
        ),
    )


def diagnostic_reference_state_table() -> dict:
    """External 96-byte D2 state-table reference (controller.hpp adaptive arm)."""
    return dict(
        name="diagnostic_reference_only_state_table",
        diagnostic_reference_only=True,
        inside_evolving_population=False,
        rows_equivalent=None,
        table_bytes=96,
        rule="state = int(cue == feedback) if cue and feedback else state; readout gather=5 if state == int(cue > 0) else move=1",
    )


def verify_known_positive() -> dict:
    """Verify 6-row known positive strictly meets representation & behavior checks."""
    spec = sixrow_known_positive()
    rows, genes = sa.decode_summed_genes(spec["strands"])
    require(rows <= MAX_ROWS, "rows exceeded six-row limit")
    # Check 1: signed-evidence accumulation, blank-gap persistence, reversal, and reset.
    h = [0] * rows
    for _ in range(12):
        h = sa.step_hidden(genes, h, EVIDENCE_SCALE)
    pos_h = h[:]
    for _ in range(19):  # odd blank gap
        h = sa.step_hidden(genes, h, 0)
    require(h == pos_h and sa.sign(h[0]) == 1, "positive polarity failed to persist across odd blank")
    for _ in range(16):
        h = sa.step_hidden(genes, h, -EVIDENCE_SCALE)
    neg_h = h[:]
    for _ in range(47):  # odd blank gap
        h = sa.step_hidden(genes, h, 0)
    require(h == neg_h and sa.sign(h[0]) == -1, "negative polarity failed to persist across blank")
    # Check 2: Layer (b) native seven-action threshold shift on actual 16-feature scores.
    pos_tri = native_seven_action_triple(genes, pos_h)
    neg_tri = native_seven_action_triple(genes, neg_h)
    require(pos_tri["actions"] == [REST, GATHER, GATHER], f"unexpected positive triple: {pos_tri}")
    require(neg_tri["actions"] == [REST, REST, GATHER], f"unexpected negative triple: {neg_tri}")
    # Check 3: existing 1-row energy-difference threshold-shift circuit (45,50) vs (57,50).
    ed_first = [1, 0, 0, 0, 0, 0, 0, 1, 0, -1]
    ed_second = [0] * 10
    ed_rows = sa.enforce_sixrow([ed_first, ed_second])
    ed_res = sa.evaluate_strands([ed_first, ed_second], ((45, 50), (57, 50)), ((REST, GATHER, GATHER), (REST, REST, GATHER)))
    require(ed_rows == 1 and ed_res["solves"], "energy-difference 1-row control failed")
    return dict(
        passed=True,
        rows=rows,
        max_rows=MAX_ROWS,
        zero_hidden_layers=True,
        zero_external_tables=True,
        input_mode="external_signed_evidence",
        externally_supplied_computation=True,
        external_computation=EXTERNAL_SIGNED_COMPUTATION,
        native_controller_input=False,
        self_connections_required=True,
        representable_in_strict_dag=False,
        pos_state=pos_h,
        neg_state=neg_h,
        native_positive_triple=pos_tri["actions"],
        native_negative_triple=neg_tri["actions"],
        energy_difference_1row_solves=True,
        strands_sha256=digest(spec["strands"]),
    )


# ---------------------------------------------------------------------------
# Layer (b): Native seven-action readout & negative control
# ---------------------------------------------------------------------------

def native_policy_weights(slope: int = 7, other_bias: int = -32) -> list[int]:
    """Build 7 x 16 = 112 integer W32 policy weights using feature 0 (bias=32) & feature 8 (cue=16*c)."""
    require(other_bias % 32 == 0, "other_bias must be divisible by native bias feature 32")
    w = [0] * (7 * 16)
    bias_w = other_bias // 32
    for action in range(7):
        if action not in (REST, GATHER):
            w[16 * action + 0] = bias_w
    w[16 * GATHER + 8] = slope  # feature 8 is 16 * cue
    return w


def native_features(
    cue: int,
    *,
    energy: int = 64,
    health: int = 64,
    stock: int = 64,
    age: int = 16,
    uid: int = 1,
    tick: int = 0,
) -> list[int]:
    """Construct exact 16-entry W32 native feature vector clipped to [-127, 127]."""
    require(cue in (-1, 0, 1), "cue must be in {-1, 0, 1}")

    def clip127(v: int) -> int:
        return max(-127, min(127, v))

    return [
        32,
        clip127(energy // 8 - 16),
        clip127(health // 4 - 16),
        clip127(stock // 4 - 16),
        0, 0, 0, 0,
        16 * cue,
        0,
        clip127(age // 8 - 16),
        16, 16,
        32 * (uid % 2) - 16,
        32 * (tick % 2) - 16,
        0,
    ]


def native_seven_action_score(
    genes: list[int],
    state: list[int],
    cue: int,
    *,
    policy: list[int] | None = None,
    features_kw: dict | None = None,
    gain: int = GAIN,
) -> dict:
    """Compute actual 7-action W32 scores and deterministic lowest-index winner."""
    pol = native_policy_weights() if policy is None else policy
    feats = native_features(cue, **(features_kw or {}))
    offsets = sa.motor_offsets(genes, state, gain=gain)
    scores = [
        sum(feats[f] * pol[16 * a + f] for f in range(16)) + offsets[a]
        for a in range(7)
    ]
    act = sa.winner(scores)
    return dict(cue=cue, features=feats, private_offsets=offsets, scores=scores, action=act)


def native_seven_action_triple(genes: list[int], state: list[int], *, policy: list[int] | None = None) -> dict:
    """Evaluate all three cues (-1, 0, +1) from the identical disposable state."""
    probes = [native_seven_action_score(genes, state, c, policy=policy) for c in (-1, 0, 1)]
    return dict(
        state=list(state),
        cues=[-1, 0, 1],
        actions=[p["action"] for p in probes],
        scores=[p["scores"] for p in probes],
        tie_policy="lowest_action_index_wins",
    )


def negative_control_fixed_slope_impossible() -> dict:
    """Prove immediate binary reversal of (-1, +1) anchors is impossible with fixed slope w."""
    # For D(cue, h) = b + 96*k(h) + 16*w*cue:
    #   Polarity +1 needs D(+1, h+) > 0 and D(-1, h+) <= 0  ==> 32*w > 0  ==> w > 0.
    #   Polarity -1 needs D(-1, h-) > 0 and D(+1, h-) <= 0  ==> 32*w < 0  ==> w < 0.
    # Contradiction for every fixed w regardless of hidden rows or state count!
    witnesses = 0
    tested_settings = 0
    for slope in (-10, -7, -3, -1, 0, 1, 3, 7, 10):
        pol = native_policy_weights(slope=slope, other_bias=-32)
        spec = sixrow_known_positive()
        _, genes = sa.decode_summed_genes(spec["strands"])
        for b in range(-2, 3):
            p = pol[:]
            p[16 * GATHER + 0] = b  # shifts intercept by 32*b
            pos_ok = []
            neg_ok = []
            for s_val in (-100, 0, 100):  # covers all sign(h) in {-1, 0, +1}
                a_neg = native_seven_action_score(genes, [s_val], -1, policy=p)["action"]
                a_pos = native_seven_action_score(genes, [s_val], 1, policy=p)["action"]
                tested_settings += 1
                if a_pos == GATHER and a_neg == REST:
                    pos_ok.append(s_val)
                if a_neg == GATHER and a_pos == REST:
                    neg_ok.append(s_val)
            if pos_ok and neg_ok:
                witnesses += 1
    require(witnesses == 0, "fixed-slope immediate binary reversal unexpectedly succeeded")
    return dict(
        control="negative_control_fixed_slope_impossible",
        impossible=True,
        passes_as_negative_control=True,
        witnesses_found=witnesses,
        tested_state_settings=tested_settings,
        proof="D(+1,h+)>0>=D(-1,h+) implies w>0; D(-1,h-)>0>=D(+1,h-) implies w<0; contradiction.",
    )


# ---------------------------------------------------------------------------
# Strategy implementations (11 shortcuts + 6-row positive + diagnostic ref)
# ---------------------------------------------------------------------------

@dataclass
class AgentState:
    hidden: list[int]
    last_pol_obs: int = 0
    last_site_outcome: dict | None = None
    meals: int = 0
    toggle: int = 0
    age: int = 0

    def clone(self) -> AgentState:
        return AgentState(
            hidden=self.hidden[:],
            last_pol_obs=self.last_pol_obs,
            last_site_outcome=None if self.last_site_outcome is None else dict(self.last_site_outcome),
            meals=self.meals,
            toggle=self.toggle,
            age=self.age,
        )


_SIXROW_SPEC = sixrow_known_positive()
_, _SIXROW_GENES = sa.decode_summed_genes(_SIXROW_SPEC["strands"])


def _init_agent(strategy: str) -> AgentState:
    require(strategy in ALL_STRATEGIES, f"unknown strategy {strategy!r}")
    return AgentState(hidden=[0])


def _predict_polarity(strategy: str, st: AgentState, tick: int) -> int:
    """Layer (a) computational polarity prediction in {-1, 0, +1} (0 = neutral/rest bias)."""
    if strategy == "sixrow_known_positive":
        return sa.sign(st.hidden[0])
    if strategy == "diagnostic_reference_only_state_table":
        # state 1 -> polarity +1, state 0 -> polarity -1
        return 1 if st.hidden[0] == 1 else -1
    if strategy == "always_gather":
        return 1
    if strategy == "constant_action":
        return -1
    if strategy == "fixed_cue":
        return 1
    if strategy == "state_zero_bias":
        return 1
    if strategy == "last_outcome":
        return st.last_pol_obs
    if strategy == "lag_one_parity":
        return 1 if (tick % 2 == 0) else -1
    if strategy == "meal_parity":
        return 1 if (st.meals % 2 == 0) else -1
    if strategy == "packet_timer":
        return 1 if ((tick // 16) % 2 == 0) else -1
    if strategy == "toggle_on_blank":
        return 1 if st.toggle == 0 else -1
    if strategy == "age_phase":
        return 1 if ((st.age // 24) % 2 == 0) else -1
    if strategy == "local_patch_avoidance":
        return st.last_pol_obs
    raise ValueError(f"unhandled strategy {strategy!r}")


def _choose_action(strategy: str, st: AgentState, cue: int, tick: int, site: int = 0) -> int:
    """Choose an action in {0=rest, 1..4=move, 5=gather}."""
    if strategy == "always_gather":
        return GATHER
    if strategy == "constant_action":
        return REST
    if strategy == "fixed_cue":
        return GATHER if cue >= 0 else REST
    if strategy == "state_zero_bias":
        return GATHER if cue >= 0 else REST
    if strategy == "local_patch_avoidance":
        if st.last_site_outcome and st.last_site_outcome.get(site, 1) < 0:
            return REST
        return GATHER if cue >= 0 else REST
    if strategy == "diagnostic_reference_only_state_table":
        if cue == 0:
            return GATHER if st.hidden[0] == 1 else REST
        return GATHER if (st.hidden[0] == int(cue > 0)) else MOVE_ACTIONS[0]
    if strategy == "sixrow_known_positive":
        # Actual native 7-action fixed-slope threshold-shift readout.
        return native_seven_action_score(_SIXROW_GENES, st.hidden, cue, features_kw=dict(tick=tick, age=st.age))["action"]
    pol = _predict_polarity(strategy, st, tick)
    if cue == 0:
        return GATHER if pol > 0 else REST
    return GATHER if (pol * cue > 0) else REST


def _probe_disposable(strategy: str, st: AgentState, tick: int, true_polarity: int) -> dict:
    """Fork identical disposable copies and probe cues (-1, +1, and 0) without mutation."""
    snapshot = st.clone()
    # Layer (a): signed probes (+1 and -1) predict reward sign under true_polarity.
    if strategy == "fixed_cue":
        pred_pos, pred_neg, pred_mid = 1, -1, 1  # hardcoded cue label -> reward +1/-1
        ok_pos = (pred_pos == true_polarity)
        ok_neg = (pred_neg == -true_polarity)
        ok_mid = (pred_mid == true_polarity)
    elif strategy == "always_gather":
        pred_pos, pred_neg, pred_mid = 1, 1, 1
        ok_pos = (pred_pos == true_polarity)
        ok_neg = (pred_neg == -true_polarity)
        ok_mid = (pred_mid == true_polarity)
    elif strategy == "constant_action":
        pred_pos, pred_neg, pred_mid = -1, -1, -1
        ok_pos = (pred_pos == true_polarity)
        ok_neg = (pred_neg == -true_polarity)
        ok_mid = (pred_mid == true_polarity)
    elif strategy == "state_zero_bias":
        pred_pos, pred_neg, pred_mid = 1, -1, 1
        ok_pos = (pred_pos == true_polarity)
        ok_neg = (pred_neg == -true_polarity)
        ok_mid = (pred_mid == true_polarity)
    else:
        pol_hat = _predict_polarity(strategy, snapshot, tick)
        # Controlled polarity readout: good_hat(cue) = pol_hat * cue for cue in {-1, +1}.
        pred_pos = pol_hat * 1
        pred_neg = pol_hat * (-1)
        pred_mid = 1 if pol_hat > 0 else -1
        ok_pos = (pred_pos == true_polarity)
        ok_neg = (pred_neg == -true_polarity)
        ok_mid = (pred_mid == true_polarity)

    # Layer (b): native seven-action evaluation for the 6-row controller (or diagnostic ref).
    if strategy == "sixrow_known_positive":
        native_triple = native_seven_action_triple(_SIXROW_GENES, snapshot.hidden)["actions"]
    elif strategy == "diagnostic_reference_only_state_table":
        native_triple = [_choose_action(strategy, snapshot, c, tick) for c in (-1, 0, 1)]
    else:
        native_triple = [_choose_action(strategy, snapshot, c, tick) for c in (-1, 0, 1)]

    # Assert caller state is untouched by disposable probes.
    require(st.hidden == snapshot.hidden and st.toggle == snapshot.toggle, "probe mutated parent state")
    return dict(
        tick=tick,
        true_polarity=true_polarity,
        probe_plus_correct=ok_pos,
        probe_minus_correct=ok_neg,
        probe_mid_correct=ok_mid,
        both_signed_correct=(ok_pos and ok_neg),
        all_three_correct=(ok_pos and ok_neg and ok_mid),
        pred_plus=pred_pos,
        pred_minus=pred_neg,
        native_triple=native_triple,
    )


def _update_agent(strategy: str, st: AgentState, cue: int, obs_feedback: int, *, site: int = 0) -> None:
    evidence_sign = cue * obs_feedback
    if strategy == "sixrow_known_positive":
        st.hidden = sa.step_hidden(_SIXROW_GENES, st.hidden, EVIDENCE_SCALE * evidence_sign)
    elif strategy == "diagnostic_reference_only_state_table":
        if cue and obs_feedback:
            st.hidden[0] = int(cue == obs_feedback)
    elif strategy == "last_outcome":
        if evidence_sign != 0:
            st.last_pol_obs = evidence_sign
    elif strategy == "local_patch_avoidance":
        if st.last_site_outcome is None:
            st.last_site_outcome = {}
        if cue != 0 and obs_feedback != 0:
            st.last_site_outcome[site] = obs_feedback
            st.last_pol_obs = obs_feedback if site == 0 else st.last_pol_obs
    if cue == 0:
        st.toggle ^= 1
    if obs_feedback != 0:
        st.meals += 1
    st.age += 1


# ---------------------------------------------------------------------------
# Schedule runners (3-layer output: computational, native_seven_action, embodied)
# ---------------------------------------------------------------------------

def _observed_feedback(arm: str, true_fb: int, cue: int, rng: Random, tick: int) -> int:
    if arm == "informative":
        return true_fb
    if arm == "omitted":
        return 0
    if arm == "unrelated":
        return rng.choice((-1, 1)) if cue != 0 else 0
    if arm == "scrambled":
        # Flip sign deterministically with parity / rng so marginal mean is zero.
        return -true_fb if (tick % 2 == 1) else true_fb
    raise ValueError(f"unsupported feedback arm {arm!r}")


def run_trace_3layer(
    strategy: str,
    steps: list[dict],
    *,
    feedback_arm: str = "informative",
    cue_relabel: bool = False,
    seed: int = 0,
    min_info_post_switch: int = MIN_INFORMATIVE_POST_SWITCH,
    intervention: str | None = None,
    initial_energy: int = 120,
    initial_health: int = 60,
    uptake: int = 7,
    upkeep: int = 1,
    move_cost: int = 1,
    lifespan: int = 512,
) -> dict:
    """Run one sequence and return separated computational, native 7-action, and embodied layers."""
    require(feedback_arm in FEEDBACK_ARMS, f"invalid feedback arm {feedback_arm!r}")
    require(intervention in (None, "reset", "sham", "restoration"), f"invalid intervention {intervention!r}")
    st = _init_agent(strategy)
    rng = Random(seed * 1009 + 17)

    # Embodied accounting (independent of Layer (a) forced exposure).
    energy = initial_energy
    health = initial_health
    x_pos, y_pos = 0, 0
    alive = True
    death_tick = None
    death_reason = None
    embodied_gathers = 0
    embodied_moves = 0
    embodied_fees = 0
    embodied_intake = 0
    embodied_info_fb = 0
    embodied_polarities = set()
    embodied_decisions = 0

    # Layer (a) paired probe scheduling: count non-blank opportunities since the last
    # switch identically across informative, unrelated, scrambled, and omitted arms.
    opportunities_since_switch = 0
    delivered_info_since_switch = 0
    blank_count = 0
    eval_probes = []
    abstained_steps = 0
    polarities_seen = set()

    for step in steps:
        tick = int(step["tick"])
        base_cue = int(step["cue_sign"])
        cue = -base_cue if cue_relabel else base_cue
        true_pol = int(step["polarity"])
        # Physical reward stays tied to physical patch marker base_cue * true_pol.
        phys_fb = (1 if (base_cue * true_pol > 0) else -1) if base_cue != 0 else 0
        obs_fb = _observed_feedback(feedback_arm, phys_fb, cue, rng, tick)
        polarities_seen.add(true_pol)
        if bool(step.get("switched", False)):
            opportunities_since_switch = 0
            delivered_info_since_switch = 0
        if base_cue == 0:
            blank_count += 1

        # Evaluate disposable probe at matched post-switch opportunity ticks.
        if opportunities_since_switch >= min_info_post_switch:
            probe_state = st.clone()
            saved_hidden = probe_state.hidden[:]
            saved_toggle = probe_state.toggle
            saved_last = probe_state.last_pol_obs
            if intervention == "reset":
                probe_state.hidden = [0]
                probe_state.toggle = 0
                probe_state.last_pol_obs = 0
                probe_state.last_site_outcome = None
            elif intervention == "sham":
                pass  # disposable copy with intact state
            elif intervention == "restoration":
                probe_state.hidden = [0]
                probe_state.toggle = 0
                probe_state.last_pol_obs = 0
                # Restore saved internal state before probing.
                probe_state.hidden = saved_hidden[:]
                probe_state.toggle = saved_toggle
                probe_state.last_pol_obs = saved_last
            # Under cue_relabel, true polarity relative to *perceived* cue flips sign!
            effective_pol = -true_pol if cue_relabel else true_pol
            eval_probes.append(_probe_disposable(strategy, probe_state, tick, effective_pol))
        else:
            abstained_steps += 1

        # Embodied decision & ledger (independent of forced computational exposure).
        if alive:
            site = (x_pos % 32) + 32 * (y_pos % 32)
            emb_action = _choose_action(strategy, st, cue, tick, site=site)
            embodied_decisions += 1
            fee = 1 if (strategy != "constant_action") else 0
            move_debit = 0
            if emb_action in MOVE_ACTIONS:
                dx, dy = {1: (0, -1), 2: (1, 0), 3: (0, 1), 4: (-1, 0)}[emb_action]
                x_pos = (x_pos + dx) % 32
                y_pos = (y_pos + dy) % 32
                move_debit = move_cost
                embodied_moves += 1
            intake = 0
            if emb_action == GATHER and base_cue != 0:
                intake = uptake if phys_fb > 0 else -uptake
                embodied_gathers += 1
                if obs_fb != 0:
                    embodied_info_fb += 1
                    embodied_polarities.add(true_pol)
            energy += intake - upkeep - (0 if emb_action == REST else 1) - move_debit - fee
            embodied_fees += fee
            embodied_intake += intake
            if phys_fb < 0 and emb_action == GATHER:
                health -= 1
            if energy <= 0 or health <= 0 or (st.age + 1) >= lifespan:
                alive = False
                death_tick = tick
                death_reason = "energy" if energy <= 0 else ("health" if health <= 0 else "lifespan")

        # Layer (a) update always receives the assigned arm's forced cue/observed feedback.
        _update_agent(strategy, st, cue, obs_fb, site=tick % 4)
        if base_cue != 0:
            opportunities_since_switch += 1
            if obs_fb != 0:
                delivered_info_since_switch += 1

    n_eval = len(eval_probes)
    both_signed_acc = sum(p["both_signed_correct"] for p in eval_probes) / n_eval if n_eval else None
    all_three_acc = sum(p["all_three_correct"] for p in eval_probes) / n_eval if n_eval else None
    mid_acc = sum(p["probe_mid_correct"] for p in eval_probes) / n_eval if n_eval else None
    return dict(
        computational=dict(
            feedback_arm=feedback_arm,
            cue_relabel=cue_relabel,
            intervention=intervention,
            evaluated_probes=n_eval,
            abstained_steps=abstained_steps,
            abstained=(n_eval == 0),
            both_signed_accuracy=both_signed_acc,
            all_three_accuracy=all_three_acc,
            middle_accuracy=mid_acc,
            blank_count=blank_count,
            polarities_seen=sorted(polarities_seen),
        ),
        native_seven_action=dict(
            sample_triple=eval_probes[-1]["native_triple"] if eval_probes else None,
            tie_policy="lowest_action_index_wins",
            uses_16_features=(strategy == "sixrow_known_positive"),
        ),
        embodied=dict(
            alive=alive,
            death_tick=death_tick,
            death_reason=death_reason,
            final_energy=energy,
            final_health=health,
            position=[x_pos, y_pos],
            decisions=embodied_decisions,
            gathers=embodied_gathers,
            moves=embodied_moves,
            controller_fees=embodied_fees,
            net_intake=embodied_intake,
            informative_feedback_steps=embodied_info_fb,
            both_polarities_exposed=(len(embodied_polarities) == 2),
        ),
    )


def _deterministic_gap_steps(gap_a: int, gap_b: int, initial_polarity: int, dwell: int = 16) -> list[dict]:
    """Construct ABA/BAB polarity schedule with exact blank gaps (gap_a, gap_b)."""
    require(initial_polarity in (-1, 1), "initial_polarity must be -1 or 1")
    steps = []
    pol = initial_polarity
    tick = 0
    phases = [
        (pol, dwell, gap_a),
        (-pol, dwell, gap_b),
        (pol, dwell, 0),
    ]
    prev_pol = None
    for p, run_len, gap_len in phases:
        for i in range(run_len):
            cue = 1 if (i % 2 == 0) else -1
            steps.append(dict(tick=tick, blank=False, polarity=p, switched=(prev_pol is not None and p != prev_pol), cue_sign=cue, marker_rank=768 if cue > 0 else 256))
            prev_pol = p
            tick += 1
        for _ in range(gap_len):
            steps.append(dict(tick=tick, blank=True, polarity=p, switched=False, cue_sign=0, marker_rank=0))
            tick += 1
    return steps


def evaluate_matched_recent_history(strategy: str) -> dict:
    """Paired histories sharing an identical recent tail but opposing older evidence."""
    # History A: 12 steps of +1 polarity, then 2 steps of -1 evidence, then 4 blank ticks.
    # History B: 12 steps of -1 polarity, then 2 steps of -1 evidence, then 4 blank ticks.
    # Both share the exact same last 6 ticks (2 harmful/negative evidence + 4 blanks)!
    def run_seq(old_pol: int) -> dict:
        st = _init_agent(strategy)
        tick = 0
        for i in range(12):
            cue = 1 if (i % 2 == 0) else -1
            fb = cue * old_pol
            _update_agent(strategy, st, cue, fb, site=i % 4)
            tick += 1
        # Shared recent tail: two (-1) evidence steps followed by four neutral blanks.
        for i in range(2):
            cue = 1 if (i % 2 == 0) else -1
            fb = -cue  # cue * fb = -1 on both histories
            _update_agent(strategy, st, cue, fb, site=(12 + i) % 4)
            tick += 1
        for _ in range(4):
            _update_agent(strategy, st, 0, 0, site=0)
            tick += 1
        return _probe_disposable(strategy, st, tick, old_pol)

    probe_a = run_seq(1)
    probe_b = run_seq(-1)
    distinguished = (
        probe_a["both_signed_correct"]
        and probe_b["both_signed_correct"]
        and probe_a["pred_plus"] != probe_b["pred_plus"]
    )
    return dict(
        tail_matched_ticks=6,
        history_a_probe=probe_a,
        history_b_probe=probe_b,
        distinguished=distinguished,
    )


def evaluate_panel(strategy: str, panel_seed: int) -> dict:
    """Evaluate one independent held-out panel across all REV-02 condition families."""
    rng = Random(panel_seed * 31337 + 99)
    # Family 1: unseen_irregular (disjoint hash domain in signed_schedule.v2_schedule).
    unseen = sched.v2_schedule(panel_seed, 128, mode="unseen_irregular", dwell_range=(16, 32), blank_prob=0.08)
    arm_results = {
        arm: run_trace_3layer(strategy, unseen["steps"], feedback_arm=arm, seed=panel_seed)
        for arm in FEEDBACK_ARMS
    }
    inf_acc = arm_results["informative"]["computational"]["all_three_accuracy"]
    unr_acc = arm_results["unrelated"]["computational"]["all_three_accuracy"]
    scr_acc = arm_results["scrambled"]["computational"]["all_three_accuracy"]
    omi_acc = arm_results["omitted"]["computational"]["all_three_accuracy"]
    unseen_abstained = arm_results["informative"]["computational"]["abstained"]
    unseen_pass = (
        not unseen_abstained
        and inf_acc is not None and inf_acc >= 0.85
        and (unr_acc is not None and inf_acc - unr_acc >= 0.25)
        and (scr_acc is not None and inf_acc - scr_acc >= 0.25)
        and (omi_acc is not None and inf_acc - omi_acc >= 0.25)
    )

    # Family 2: random switch times (irregular, blanks_no_reversal, reversals_no_blank, steady).
    steady = sched.v2_schedule(panel_seed + 1_000_000, 80, mode="steady")
    blanks_only = sched.v2_schedule(panel_seed + 2_000_000, 96, mode="blanks_no_reversal", blank_prob=0.12)
    steady_res = run_trace_3layer(strategy, steady["steps"], seed=panel_seed)
    blanks_res = run_trace_3layer(strategy, blanks_only["steps"], seed=panel_seed)
    steady_pass = (
        (steady_res["computational"]["all_three_accuracy"] or 0.0) >= 0.90
        and (blanks_res["computational"]["all_three_accuracy"] or 0.0) >= 0.90
    )

    # Family 3: both initial polarities (ABA/BAB) x all 4 (even/odd, even/odd) mixed-parity gaps.
    parity_pass = True
    parity_details = {}
    for g_a, g_b in PARITY_GAP_PAIRS:
        for init_pol in (1, -1):
            steps = _deterministic_gap_steps(g_a, g_b, init_pol, dwell=16)
            res = run_trace_3layer(strategy, steps, seed=panel_seed)
            acc = res["computational"]["all_three_accuracy"] or 0.0
            key = f"gap_{g_a}_{g_b}_pol_{init_pol}"
            parity_details[key] = acc
            if acc < 0.90:
                parity_pass = False

    # Family 4: cue relabeling on unseen irregular schedule.
    relabel_res = run_trace_3layer(strategy, unseen["steps"], cue_relabel=True, seed=panel_seed)
    relabel_pass = (
        not relabel_res["computational"]["abstained"]
        and (relabel_res["computational"]["all_three_accuracy"] or 0.0) >= 0.85
    )

    # Family 5: matched recent history with different older evidence.
    recent_res = evaluate_matched_recent_history(strategy)
    recent_pass = recent_res["distinguished"]

    # Family 6: interventions (reset, sham, restoration) from identical disposable states.
    sham_res = run_trace_3layer(strategy, unseen["steps"], intervention="sham", seed=panel_seed)
    reset_res = run_trace_3layer(strategy, unseen["steps"], intervention="reset", seed=panel_seed)
    restore_res = run_trace_3layer(strategy, unseen["steps"], intervention="restoration", seed=panel_seed)
    sham_acc = sham_res["computational"]["all_three_accuracy"]
    reset_acc = reset_res["computational"]["all_three_accuracy"]
    restore_acc = restore_res["computational"]["all_three_accuracy"]
    intervention_pass = (
        sham_acc is not None
        and reset_acc is not None
        and restore_acc is not None
        and sham_acc == inf_acc
        and restore_acc == inf_acc
        and sham_acc >= 0.85
        and (sham_acc - reset_acc) >= 0.20
    )

    families = dict(
        unseen_irregular=dict(passed=unseen_pass, abstained=unseen_abstained),
        steady_and_blanks=dict(passed=steady_pass, abstained=False),
        mixed_parity_gaps=dict(passed=parity_pass, abstained=False),
        cue_relabeling=dict(passed=relabel_pass, abstained=relabel_res["computational"]["abstained"]),
        matched_recent_history=dict(passed=recent_pass, abstained=False),
        interventions=dict(passed=intervention_pass, abstained=(sham_acc is None)),
    )
    overall_abstained = any(f["abstained"] for f in families.values())
    overall_pass = (not overall_abstained) and all(f["passed"] for f in families.values())
    _ = rng  # reserved deterministic seed context
    return dict(
        strategy=strategy,
        panel_seed=panel_seed,
        overall_pass=overall_pass,
        overall_abstained=overall_abstained,
        families=families,
        unseen_schedule_sha256=unseen["sha256"],
        layers=dict(
            computational=arm_results["informative"]["computational"],
            native_seven_action=arm_results["informative"]["native_seven_action"],
            embodied=arm_results["informative"]["embodied"],
        ),
        contrasts=dict(
            inf_minus_unrelated=(None if inf_acc is None or unr_acc is None else inf_acc - unr_acc),
            inf_minus_scrambled=(None if inf_acc is None or scr_acc is None else inf_acc - scr_acc),
            inf_minus_omitted=(None if inf_acc is None or omi_acc is None else inf_acc - omi_acc),
            sham_minus_reset=(None if sham_acc is None or reset_acc is None else sham_acc - reset_acc),
        ),
        parity_details=parity_details,
    )


def _binomial_summary(hits: int, evaluated: int, abstained: int, total: int) -> dict:
    if evaluated == 0:
        return dict(
            hits=0, evaluated=0, abstained=abstained, total=total,
            rate=None, ci95_two_sided=[0.0, 1.0], one_sided_upper=1.0,
        )
    yb = yield_bounds.interval(hits, evaluated)
    return dict(
        hits=hits,
        evaluated=evaluated,
        abstained=abstained,
        total=total,
        rate=hits / evaluated,
        ci95_two_sided=yb["interval"],
        one_sided_upper=yb["one_sided_upper"],
    )


def calibrate(n_panels: int = 100, base_seed: int = 50_000) -> dict:
    """Calibrate all 11 shortcuts + positives on >=100 panels, separating native vs external inputs."""
    t0 = time.perf_counter()
    integer(n_panels, 100, 10_000)
    family_names = (
        "unseen_irregular",
        "steady_and_blanks",
        "mixed_parity_gaps",
        "cue_relabeling",
        "matched_recent_history",
        "interventions",
    )
    # Audit leakage on the exact unseen held-out schedule pool used for calibration.
    pool = [
        sched.v2_schedule(base_seed + i, 128, mode="unseen_irregular", dwell_range=(16, 32), blank_prob=0.08)
        for i in range(n_panels)
    ]
    leakage = sched.audit_leakage(pool)
    require(leakage["passed"], f"held-out calibration schedules leaked: {leakage['leaked_pairs']}")

    strategies_out = {}
    for strategy in ALL_STRATEGIES:
        overall_hits = 0
        overall_abs = 0
        fam_hits = Counter()
        fam_abs = Counter()
        alive_count = 0
        both_exp_count = 0
        for i in range(n_panels):
            rec = evaluate_panel(strategy, base_seed + i)
            if rec["overall_abstained"]:
                overall_abs += 1
            elif rec["overall_pass"]:
                overall_hits += 1
            for fam in family_names:
                f = rec["families"][fam]
                if f["abstained"]:
                    fam_abs[fam] += 1
                elif f["passed"]:
                    fam_hits[fam] += 1
            emb = rec["layers"]["embodied"]
            alive_count += int(emb["alive"])
            both_exp_count += int(emb["both_polarities_exposed"])
        evaluated = n_panels - overall_abs
        is_positive = strategy in POSITIVE_STRATEGIES
        overall_stats = _binomial_summary(overall_hits, evaluated, overall_abs, n_panels)
        strategies_out[strategy] = dict(
            strategy=strategy,
            role="diagnostic_reference_only" if strategy == "diagnostic_reference_only_state_table" else ("known_positive_sixrow" if is_positive else "shortcut_baseline"),
            diagnostic_reference_only=(strategy == "diagnostic_reference_only_state_table"),
            inside_evolving_population=(strategy != "diagnostic_reference_only_state_table"),
            overall=overall_stats,
            metric_label=("sensitivity" if is_positive else "false_positive_rate"),
            families={
                fam: _binomial_summary(fam_hits[fam], n_panels - fam_abs[fam], fam_abs[fam], n_panels)
                for fam in family_names
            },
            embodied_summary=dict(
                survived_panels=alive_count,
                both_polarities_exposed_panels=both_exp_count,
            ),
        )

    native_inputs = evaluate_native_controller_inputs()
    known_pos = verify_known_positive()
    neg_ctrl = negative_control_fixed_slope_impossible()
    stats = eimf_statistics_summary()
    external_signed = dict(
        input_mode="external_signed_evidence",
        externally_supplied_computation=True,
        external_computation=EXTERNAL_SIGNED_COMPUTATION,
        native_controller_input=False,
        note=(
            "x = 127 * cue * obs_fb and feature[8] = 16 * cue are externally supplied "
            "preprocessing inputs NOT present in native W32 / mem::Net controller inputs."
        ),
        known_positive_verification=known_pos,
        negative_control=neg_ctrl,
        shortcut_strategies=list(SHORTCUT_STRATEGIES),
        positive_strategies=list(POSITIVE_STRATEGIES),
        strategies=strategies_out,
    )
    scientific_body = dict(
        schema=SCHEMA,
        execution_authority=False,
        max_rows=MAX_ROWS,
        n_panels_per_strategy=n_panels,
        base_seed=base_seed,
        leakage_audit_passed=leakage["passed"],
        leakage_audit_leaked_pairs=leakage["leaked_pairs"],
        native_controller_inputs=native_inputs,
        externally_supplied_signed_evidence=external_signed,
        known_positive_verification=known_pos,
        negative_control=neg_ctrl,
        eimf_statistics=stats,
        shortcut_strategies=list(SHORTCUT_STRATEGIES),
        positive_strategies=list(POSITIVE_STRATEGIES),
        strategies=strategies_out,
    )
    sci_hash = digest(scientific_body)
    exec_meta = dict(
        elapsed_seconds=time.perf_counter() - t0,
        timing_excluded_from_scientific_sha256=True,
    )
    body = dict(
        **scientific_body,
        scientific_sha256=sci_hash,
        sha256=sci_hash,
        execution_metadata=exec_meta,
        execution_metadata_sha256=digest(exec_meta),
    )
    return body


def eimf_statistics_summary() -> dict:
    """Delegate to EIMF evidence.py and yield_bounds.py for exact reference numbers."""
    p = evidence.plan(endpoints=1, gap=0.10)
    crit_592, _ = evidence._critical(1, 592)
    radius_592 = float(2 * crit_592)  # width = 2 for [-1, 1]
    y256 = yield_bounds.interval(0, 256)
    require(p["required_origins"] == 2365, f"expected 2365 origins, got {p['required_origins']}")
    require(abs(radius_592 - 0.1116352569228143) < 1e-6, f"unexpected n=592 radius {radius_592}")
    require(radius_592 > 0.10, "n=592 radius must exceed 0.10 gap")
    require(abs(y256["one_sided_upper"] - 0.011633876163170243) < 1e-6, f"unexpected 0/256 bound {y256['one_sided_upper']}")
    return dict(
        single_endpoint_gap_010_power_090=dict(
            required_origins=p["required_origins"],
            radius_at_required=p["radius"],
            range=p["range"],
            alpha=p["alpha"],
            power=p["power"],
        ),
        n_592_radius=dict(
            origins=592,
            radius=radius_592,
            excludes_010_from_zero=(radius_592 <= 0.10),
        ),
        zero_of_256_yield_bound=dict(
            successes=0,
            assigned=256,
            one_sided_upper=y256["one_sided_upper"],
            one_sided_upper_percent=100.0 * y256["one_sided_upper"],
            two_sided_upper=y256["interval"][1],
        ),
    )


if __name__ == "__main__":
    import json

    print(json.dumps(calibrate(n_panels=100), indent=2, sort_keys=True))
