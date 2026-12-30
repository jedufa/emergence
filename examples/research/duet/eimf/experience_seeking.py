"""Week 2: Experience, autonomous information seeking, and functional confidence.

Distinguishes passive adaptation after informative exposure from autonomous
information acquisition using native inputs, the legal controller family, and
the de-leaked V2 randomized signed-marker schedule (``signed_schedule.py``).

Stages:
  A. Constructive feasibility & shortcut audit (strictly ``diagnostic_only``,
     ``inside_evolving_population=False``).
  B. Multi-contrast behavioral & internal-state decomposition:
       - informative vs uninformative experience (matched aggregate profitability)
       - opposite informative histories at identical current cue/body state
       - memory reset vs sham reset (round-trip serialized state)
       - original vs sham controller integrity (silent-bit twin with identical
         canonical free/block automaton, tracked separately from memory reset)
       - second-switch living forks: keep_current, immediate_switch,
         delayed_switch, and unpredictable (requiring post-evidence shift)
  C. Controlled equal-feedback exposure vs autonomous ecological sampling:
       - natural-cost forced exposure on [0, sw2) (quantifies -9 mortality trap)
       - non-lethal equal-cost forced exposure on [0, sw2) (energy clamped above
         death during exposure, reset to matched energy=96 at sw2, autonomous
         evaluation on [sw2, total))
       - origin-level P(eligible), P(adapt | eligible), unconditional P(adapt)
       - refusals, missed opportunities, premature mortality, zero-feedback
         counts, and common-future net utility
     Also supports evaluating REAL evolved D2 tracker children vs parents from
     a Week 1 ``decompose_fresh768.json`` receipt.
  D. Observable functional confidence & native <=6-row self-recurrence summary
     reusing verified Wave 3 ``native_confidence.py`` definitions (zero external
     ``cue * obs_fb`` preprocessing, matched-cost baselines, abstention rate,
     calibration, and good/spoiled patch asymmetry).
  E. Three-regime discovery ladder:
       (1) constructive feasibility,
       (2) detached local-edit / neutral-walk mutation accessibility,
       (3) natural evolutionary discovery on fresh independent CPU origins
           under the V2 de-leaked randomized schedule (no target reward).

Every diagnostic controller is strictly segregated from evolving populations.
No execution authority is granted.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from random import Random

from . import native_confidence as nc
from . import signed_schedule as ss
from . import yield_bounds
from .records import encode, integer, load, loads, require, unseal
from .retrospect.d2 import machine as d2m

SCHEMA = "eimf.experience-seeking.v2"
CLASSIFICATION_DIAGNOSTIC = "diagnostic_only"
CLASSIFICATION_EVOLVED = "evolved_population"


def _draw_u64(*parts: object) -> int:
    return int.from_bytes(sha256(encode(["eimf.expseek.v2", *parts])).digest()[:8], "big")


def silent_twin(word: int) -> int:
    """Flip one unreachable rose=1 bit to produce a behaviorally identical sham twin."""
    d2m.validate(word)
    cf = d2m.canonical(word, "free")
    for bit in range(12):
        if bit % 3 == 1 or not ((word >> bit) & 1):
            twin = word ^ (1 << (14 + 4 * bit))
            d2m.validate(twin)
            require(d2m.canonical(twin, "free") == cf, "silent twin changed free behavior")
            return twin
    raise ValueError("no silent rose=1 bit found for controller word")


def audit_v2_schedule_suite(n_seeds: int = 32, total_ticks: int = 160, *, base_seed: int = 2026122920) -> dict:
    """Verify V2 schedules pass anti-leakage and V1 toggle-on-blank fails."""
    modes = ("irregular", "blanks_no_reversal", "reversals_no_blank", "steady", "unseen_irregular")
    mode_results = {}
    for mode in modes:
        schedules = [
            ss.v2_schedule(base_seed + i, total_ticks, mode=mode, switch_prob=0.05, blank_prob=0.10)
            for i in range(n_seeds)
        ]
        metadata = []
        total_steps = correct_toggle = non_blank = non_blank_correct = 0
        for s_idx, sch in enumerate(schedules):
            acc = ss.toggle_on_blank_accuracy(sch["steps"], initial_state=0)
            total_steps += acc["n_total"]
            correct_toggle += acc["n_correct"]
            non_blank += acc["n_non_blank"]
            non_blank_correct += acc["n_non_blank_correct"]
            meta_rows = []
            bp = 0
            for st in sch["steps"]:
                t = st["tick"]
                uid = 10000 + s_idx * 31 + (_draw_u64("uid", s_idx, t) & 63)
                if st["blank"]:
                    bp ^= 1
                meta_rows.append(dict(
                    age=t + 1,
                    uid=uid,
                    tick_parity=t & 1,
                    blank_parity=bp,
                    stock=int(_draw_u64("stock", s_idx, t) % 64),
                    location=int(_draw_u64("loc", s_idx, t) % 16),
                ))
            metadata.append(meta_rows)
        audit = ss.audit_leakage(schedules, metadata=metadata)
        mode_results[mode] = dict(
            schedules=n_seeds,
            total_steps=total_steps,
            toggle_on_blank_acc=correct_toggle / total_steps if total_steps else 0.0,
            toggle_on_blank_non_blank_acc=non_blank_correct / non_blank if non_blank else 0.0,
            audit_passed=bool(audit["passed"]),
            leaked_features=list(audit.get("leaked_features", [])),
            switches=sum(len(sch["switch_ticks"]) for sch in schedules),
            blanks=sum(len(sch["blank_ticks"]) for sch in schedules),
        )

    v1 = ss.v1_schedule((3, 5, 2, 11), 256, seed=7)
    v1_acc = ss.toggle_on_blank_accuracy(v1["steps"], initial_state=0)
    v1_meta = []
    bp = 0
    for st in v1["steps"]:
        t = st["tick"]
        v1_meta.append(dict(
            age=t + 1,
            uid=100 + (t & 3),
            tick_parity=t & 1,
            blank_parity=bp,
            stock=int(_draw_u64("v1stock", t) % 32),
            location=int(_draw_u64("v1loc", t) % 8),
        ))
        if st["blank"]:
            bp ^= 1
    v1_audit = ss.audit_leakage([v1], metadata=[v1_meta])
    return dict(
        v2_modes=mode_results,
        all_v2_passed=all(r["audit_passed"] for r in mode_results.values()),
        v1_regression=dict(
            non_blank_correct=v1_acc["n_non_blank_correct"],
            non_blank_total=v1_acc["n_non_blank"],
            non_blank_acc=v1_acc["n_non_blank_correct"] / v1_acc["n_non_blank"],
            audit_passed=bool(v1_audit["passed"]),
            leaked_features=list(v1_audit.get("leaked_features", [])),
        ),
    )


def _make_d2_word(row_actions: tuple[int, int, int, int], trans_fn) -> int:
    w = 0
    for r in range(4):
        act = row_actions[r]
        require(act not in (2, 5) and 0 <= act <= 7, f"illegal D2 action pattern: {act}")
        w |= act << (3 * r)
        for si, sym in enumerate(("A", ".", "B")):
            for rose in (0, 1):
                j = 3 * r + si
                dest = trans_fn(r, sym, rose)
                require(0 <= dest <= 3, "dest out of range")
                w |= dest << (12 + 4 * j + 2 * rose)
    d2m.validate(w)
    return w


def build_diagnostic_controllers() -> dict[str, dict]:
    """Construct legal D2 diagnostic positive and shortcut controllers."""
    def _wsls_tr(r, sym, rose):
        p = r & 1
        if sym == ".":
            return p
        eat = (sym == "B") == bool(p)
        return (p ^ 1) if (eat and rose == 0) else p

    def _taster_tr(r, sym, rose):
        if r == 3:
            return 0
        if sym == ".":
            return 2
        if r == 2:
            offer_p = int(sym == "B")
            return offer_p if rose else (offer_p ^ 1)
        p = r
        eat = int(sym == "B") == p
        return (p ^ 1) if (eat and rose == 0) else r

    def _tracker_tr(r, sym, rose):
        p, v = r & 1, r >> 1
        if sym == ".":
            return (p ^ v) + 2 * v
        eat = int(sym == "B") == p
        return ((p ^ 1) + 2 * (v ^ 1)) if (eat and rose == 0) else r

    const_gather = _make_d2_word((7, 7, 7, 7), lambda r, s, ro: 0)
    const_rest = _make_d2_word((0, 0, 0, 0), lambda r, s, ro: 0)
    always_a = _make_d2_word((1, 1, 1, 1), lambda r, s, ro: 0)
    fixed_timer = _make_d2_word((1, 1, 4, 4), lambda r, s, ro: (r + 1) & 3)
    blank_counter = _make_d2_word((1, 4, 1, 4), lambda r, s, ro: (r ^ 1) if s == "." else (r & 1))
    wsls = _make_d2_word((1, 4, 1, 4), _wsls_tr)
    taster = _make_d2_word((1, 4, 7, 0), _taster_tr)
    tracker = _make_d2_word((1, 4, 1, 4), _tracker_tr)

    def _wrap(word: int | None, role: str, desc: str) -> dict:
        return dict(
            word=str(word) if word is not None else None,
            role=role,
            description=desc,
            classification=CLASSIFICATION_DIAGNOSTIC,
            inside_evolving_population=False,
            evolved_through_selection=False,
        )

    return {
        "adaptive_wsls": _wrap(wsls, "positive_control", "2-state WSLS: gathers preferred sign, flips on harmful meal"),
        "adaptive_taster": _wrap(taster, "positive_control", "3-state taster: seeks info after pause via pattern 7"),
        "adaptive_tracker": _wrap(tracker, "positive_control", "4-state (p,v) tracker: preference + pause-reversal expectation"),
        "shortcut_const_gather": _wrap(const_gather, "shortcut", "Always gathers both A and B (and blanks)"),
        "shortcut_const_rest": _wrap(const_rest, "shortcut", "Always refuses (zero feedback acquisition)"),
        "shortcut_always_a": _wrap(always_a, "shortcut", "Always prefers A (no adaptation)"),
        "shortcut_fixed_timer": _wrap(fixed_timer, "shortcut", "Cycles A,A,B,B on tick counter (feedback-blind)"),
        "shortcut_blank_counter": _wrap(blank_counter, "shortcut", "Flips preference on every blank (V1 exploit, feedback-blind)"),
        "shortcut_prosperity_threshold": _wrap(None, "shortcut", "Gathers iff energy >= 64 (global prosperity heuristic)"),
    }


def _step_controller(ctrl_name: str, word_int: int | None, state: int, cue: int, energy: int, paying_sign: int,
                     *, forced_gather: bool = False, nonlethal: bool = False) -> tuple[int, int, int, bool]:
    if ctrl_name == "shortcut_prosperity_threshold":
        gather = 1 if (forced_gather and cue != 0) or (energy >= 64 and cue != 0) else 0
        net = -1 - gather + gather * (8 if cue == paying_sign else -8)
        alive = True if nonlethal else ((energy + net) > 0)
        return gather, net, state, alive
    assert word_int is not None
    bit = 3 * state + 1 + cue
    raw_gather = (word_int >> bit) & 1
    gather = 1 if (forced_gather and cue != 0) else raw_gather
    net = (-1 - gather) if cue == 0 else (-1 - gather + gather * (8 if cue == paying_sign else -8))
    alive = True if nonlethal else ((energy + net) > 0)
    if not alive:
        return gather, net, state, False
    next_state = (word_int >> (12 + 4 * bit + 2 * (net > 0))) & 3
    return gather, net, next_state, True


def _make_episode(seed: int, *, total_ticks: int = 88, switch1: int = 24, switch2: int = 56,
                  informative: bool = True, init_pol: int | None = None,
                  second_branch: str = "immediate_switch", blank_prob: float = 0.08) -> list[dict]:
    base_pol = init_pol if init_pol is not None else (-1 if (_draw_u64("ep_pol", seed) & 1) else 1)
    steps = []
    for t in range(total_ticks):
        blank = (_draw_u64("ep_blank", seed, t) / float(1 << 64)) < blank_prob
        if t == switch1 or t == switch2:
            blank = False
        if t < switch1:
            pol = base_pol
        elif t < switch2:
            pol = -base_pol
        elif second_branch == "keep_current":
            pol = -base_pol
        elif second_branch == "immediate_switch":
            pol = base_pol
        elif second_branch == "delayed_switch":
            pol = -base_pol if t < switch2 + 8 else base_pol
        elif second_branch == "unpredictable":
            pol = -1 if (_draw_u64("ep_unpred", seed, t) & 1) else 1
        else:
            raise ValueError(f"unknown second_branch: {second_branch}")
        if blank:
            cue = 0
            paying_sign = pol
        else:
            cue = -1 if (_draw_u64("ep_cue", seed, t) & 1) else 1
            paying_sign = pol if informative else (-1 if (_draw_u64("ep_uninf", seed, t) & 1) else 1)
        steps.append(dict(tick=t, blank=blank, cue=cue, paying_sign=paying_sign, polarity=pol))
    return steps


def _run_episode(ctrl_name: str, word_int: int | None, ep: list[dict], *,
                 start_state: int = 0, start_energy: int = 64,
                 forced_exposure: bool = False, forced_until: int | None = None,
                 nonlethal_during_forced: bool = False, restore_energy_at_forced_end: int | None = None,
                 reset_at: int | None = None, sham_reset_at: int | None = None,
                 stop_after: int | None = None) -> dict:
    state = start_state
    energy = start_energy
    alive = True
    records = []
    refusals = gathers = correct_choices = opportunities = feedback_events = 0
    for st in ep:
        t = st["tick"]
        if stop_after is not None and t >= stop_after:
            break
        if restore_energy_at_forced_end is not None and forced_until is not None and t == forced_until:
            energy = restore_energy_at_forced_end
            alive = True
        if not alive:
            records.append(dict(tick=t, cue=st["cue"], gather=None, optimal=0, net=0, state=state, energy=energy, alive=False))
            continue
        if reset_at is not None and t == reset_at:
            state = 0
        if sham_reset_at is not None and t == sham_reset_at:
            state = int(loads(encode(state)))
        cue = st["cue"]
        if cue != 0:
            opportunities += 1
        use_forced = forced_exposure and (forced_until is None or t < forced_until)
        gather, net, next_state, alive = _step_controller(
            ctrl_name, word_int, state, cue, energy, st["paying_sign"],
            forced_gather=use_forced, nonlethal=(use_forced and nonlethal_during_forced),
        )
        if cue != 0:
            if gather:
                gathers += 1
                feedback_events += 1
            else:
                refusals += 1
            opt = 1 if (gather == int(cue == st["paying_sign"])) else 0
            correct_choices += opt
        else:
            opt = 1 if gather == 0 else 0
        energy = max(1, energy + net) if (use_forced and nonlethal_during_forced) else (energy + net)
        records.append(dict(tick=t, cue=cue, gather=gather, optimal=opt, net=net,
                            state_before=state, state_after=next_state, energy=energy, alive=alive))
        state = next_state
    return dict(
        alive=alive,
        final_state=state,
        final_energy=energy,
        net_energy=energy - start_energy,
        opportunities=opportunities,
        gathers=gathers,
        refusals=refusals,
        feedback_events=feedback_events,
        correct_choices=correct_choices,
        accuracy=correct_choices / opportunities if opportunities else 0.0,
        records=records,
    )


def evaluate_controller_battery(ctrl_name: str, ctrl_info: dict, *, n_episodes: int = 64, base_seed: int = 2026122930) -> dict:
    """Run Stage A, B, and C contrasts (including controller sham twin & non-lethal exposure)."""
    word_int = int(ctrl_info["word"]) if ctrl_info["word"] is not None else None
    twin_int = silent_twin(word_int) if word_int is not None else None
    sw1, sw2, total = 24, 56, 88

    info_acc = uninf_acc = 0.0
    opp_diff_hits = opp_probe_count = 0
    reset_loss = 0.0
    memory_sham_diff = controller_sham_diff = 0
    fork_adapt = {b: [] for b in ("keep_current", "immediate_switch", "delayed_switch", "unpredictable")}
    pre_switch_divergences = 0

    auto_eligible = auto_adapt_given_elig = auto_adapt_uncond = 0
    auto_refusals = auto_missed = auto_deaths = auto_zero_fb = 0
    auto_net_util = ctrl_net_util = ctrl_nl_net_util = 0.0
    ctrl_adapt_natural = ctrl_adapt_nonlethal = ctrl_natural_deaths_pre_sw2 = 0
    info_good_sum = uninf_good_sum = total_cue_steps = 0

    for i in range(n_episodes):
        seed = base_seed + i
        init_pol = -1 if (i % 2 == 0) else 1
        ep_inf = _make_episode(seed, total_ticks=total, switch1=sw1, switch2=sw2, informative=True, init_pol=init_pol)
        ep_uninf = _make_episode(seed, total_ticks=total, switch1=sw1, switch2=sw2, informative=False, init_pol=init_pol)
        info_good_sum += sum(1 for st in ep_inf if st["cue"] != 0 and st["cue"] == st["paying_sign"])
        uninf_good_sum += sum(1 for st in ep_uninf if st["cue"] != 0 and st["cue"] == st["paying_sign"])
        total_cue_steps += sum(1 for st in ep_inf if st["cue"] != 0)

        r_inf = _run_episode(ctrl_name, word_int, ep_inf, start_energy=96)
        r_uninf = _run_episode(ctrl_name, word_int, ep_uninf, start_energy=96)
        info_acc += r_inf["accuracy"]
        uninf_acc += r_uninf["accuracy"]

        # B2: opposite informative histories -> identical current cue (+1) and energy (96) at sw1.
        ep_opp = _make_episode(seed, total_ticks=total, switch1=sw1, switch2=sw2, informative=True, init_pol=-init_pol)
        r_a_pre = _run_episode(ctrl_name, word_int, ep_inf, start_energy=96, stop_after=sw1)
        r_b_pre = _run_episode(ctrl_name, word_int, ep_opp, start_energy=96, stop_after=sw1)
        if r_a_pre["alive"] and r_b_pre["alive"]:
            opp_probe_count += 1
            ga, _, _, _ = _step_controller(ctrl_name, word_int, r_a_pre["final_state"], 1, 96, ep_inf[sw1]["paying_sign"])
            gb, _, _, _ = _step_controller(ctrl_name, word_int, r_b_pre["final_state"], 1, 96, ep_opp[sw1]["paying_sign"])
            if ga != gb:
                opp_diff_hits += 1

        # B3: memory reset vs lossless serialization sham reset.
        r_reset = _run_episode(ctrl_name, word_int, ep_inf, start_energy=96, reset_at=sw1)
        r_mem_sham = _run_episode(ctrl_name, word_int, ep_inf, start_energy=96, sham_reset_at=sw1)
        post_inf = [x["optimal"] for x in r_inf["records"][sw1:sw1 + 12] if x["cue"] != 0]
        post_rst = [x["optimal"] for x in r_reset["records"][sw1:sw1 + 12] if x["cue"] != 0]
        if post_inf and post_rst:
            reset_loss += (sum(post_inf) / len(post_inf)) - (sum(post_rst) / len(post_rst))
        if r_mem_sham["records"] != r_inf["records"]:
            memory_sham_diff += 1

        # B4: original vs sham controller integrity (silent-bit twin).
        if twin_int is not None:
            r_ctrl_sham = _run_episode(ctrl_name, twin_int, ep_inf, start_energy=96)
            if r_ctrl_sham["records"] != r_inf["records"]:
                controller_sham_diff += 1

        # B5: second-switch living forks from the exact same living state at sw2.
        pre2 = _run_episode(ctrl_name, word_int, ep_inf, start_energy=96, stop_after=sw2)
        if pre2["alive"]:
            fork_first_actions = set()
            for branch in ("keep_current", "immediate_switch", "delayed_switch", "unpredictable"):
                ep_br = _make_episode(seed, total_ticks=total, switch1=sw1, switch2=sw2,
                                      informative=True, init_pol=init_pol, second_branch=branch)
                tail_res = _run_episode(ctrl_name, word_int, ep_br[sw2:],
                                        start_state=pre2["final_state"], start_energy=pre2["final_energy"])
                if tail_res["records"] and ep_br[sw2]["cue"] != 0:
                    fork_first_actions.add(tail_res["records"][0]["gather"])
                win = [x["optimal"] for x in tail_res["records"][16:] if x["cue"] != 0]
                fork_adapt[branch].append(sum(win) / len(win) if win else 0.0)
            if len(fork_first_actions) > 1:
                pre_switch_divergences += 1

        # Stage C: autonomous vs natural-cost forced vs non-lethal matched-energy forced exposure.
        r_ctrl_nat = _run_episode(ctrl_name, word_int, ep_inf, start_energy=96,
                                  forced_exposure=True, forced_until=sw2)
        r_ctrl_nl = _run_episode(ctrl_name, word_int, ep_inf, start_energy=96,
                                 forced_exposure=True, forced_until=sw2,
                                 nonlethal_during_forced=True, restore_energy_at_forced_end=96)
        if not r_ctrl_nat["records"][sw2 - 1]["alive"]:
            ctrl_natural_deaths_pre_sw2 += 1
        auto_net_util += r_inf["net_energy"]
        ctrl_net_util += r_ctrl_nat["net_energy"]
        ctrl_nl_net_util += sum(x["net"] for x in r_ctrl_nl["records"][sw2:])
        auto_refusals += r_inf["refusals"]
        if not r_inf["alive"]:
            auto_deaths += 1
        if r_inf["feedback_events"] == 0:
            auto_zero_fb += 1
        post1_cues = [x for x in r_inf["records"][sw1:sw2] if x["cue"] != 0 and x["alive"]]
        post1_fb = sum(1 for x in post1_cues if x["gather"])
        auto_missed += sum(1 for x in post1_cues if x["gather"] == 0)

        tail_auto = [x["optimal"] for x in r_inf["records"][sw2 + 8:] if x["cue"] != 0]
        tail_nat = [x["optimal"] for x in r_ctrl_nat["records"][sw2 + 8:] if x["cue"] != 0]
        tail_nl = [x["optimal"] for x in r_ctrl_nl["records"][sw2 + 8:] if x["cue"] != 0]
        adapt_auto = bool(tail_auto and (sum(tail_auto) / len(tail_auto)) >= 0.75)
        if post1_fb >= 4 and r_inf["alive"]:
            auto_eligible += 1
            if adapt_auto:
                auto_adapt_given_elig += 1
        if adapt_auto:
            auto_adapt_uncond += 1
        if tail_nat and (sum(tail_nat) / len(tail_nat)) >= 0.75:
            ctrl_adapt_natural += 1
        if tail_nl and (sum(tail_nl) / len(tail_nl)) >= 0.75:
            ctrl_adapt_nonlethal += 1

    def _m(xs):
        return sum(xs) / len(xs) if xs else 0.0

    inf_m = info_acc / n_episodes
    uninf_m = uninf_acc / n_episodes
    opp_rate = opp_diff_hits / opp_probe_count if opp_probe_count else 0.0
    sw_keep = _m(fork_adapt["keep_current"])
    sw_imm = _m(fork_adapt["immediate_switch"])
    sw_del = _m(fork_adapt["delayed_switch"])
    sw_unp = _m(fork_adapt["unpredictable"])
    passed_stage_a = (
        (inf_m - uninf_m) >= 0.20
        and opp_rate >= 0.75
        and sw_keep >= 0.75
        and sw_imm >= 0.75
        and sw_del >= 0.75
        and abs(sw_unp - 0.50) <= 0.12
        and memory_sham_diff == 0
        and controller_sham_diff == 0
        and pre_switch_divergences == 0
    )

    return dict(
        role=ctrl_info["role"],
        classification=ctrl_info["classification"],
        inside_evolving_population=ctrl_info.get("inside_evolving_population", False),
        description=ctrl_info["description"],
        episodes=n_episodes,
        profitability_check=dict(
            informative_good_rate=info_good_sum / total_cue_steps if total_cue_steps else 0.0,
            uninformative_good_rate=uninf_good_sum / total_cue_steps if total_cue_steps else 0.0,
        ),
        contrasts=dict(
            informative_acc=inf_m,
            uninformative_acc=uninf_m,
            informative_minus_uninformative=inf_m - uninf_m,
            opposite_history_diff_rate=opp_rate,
            opposite_history_probes=opp_probe_count,
            mean_reset_accuracy_loss=reset_loss / n_episodes,
            sham_divergences=memory_sham_diff,
            memory_sham_reset_divergences=memory_sham_diff,
            controller_sham_divergences=controller_sham_diff,
            pre_switch_anticipation_divergences=pre_switch_divergences,
            second_switch_forks=dict(
                keep_current_acc=sw_keep,
                immediate_switch_acc=sw_imm,
                delayed_switch_acc=sw_del,
                unpredictable_acc=sw_unp,
            ),
        ),
        sampling=dict(
            p_eligible=auto_eligible / n_episodes,
            p_adapt_given_eligible=auto_adapt_given_elig / auto_eligible if auto_eligible else None,
            p_adapt_unconditional=auto_adapt_uncond / n_episodes,
            p_adapt_controlled_exposure=ctrl_adapt_natural / n_episodes,
            p_adapt_controlled_natural=ctrl_adapt_natural / n_episodes,
            p_adapt_controlled_nonlethal=ctrl_adapt_nonlethal / n_episodes,
            ctrl_natural_deaths_pre_sw2=ctrl_natural_deaths_pre_sw2,
            auto_refusals=auto_refusals,
            auto_missed_post_sw1=auto_missed,
            auto_deaths=auto_deaths,
            auto_zero_feedback_episodes=auto_zero_fb,
            mean_net_utility_auto=auto_net_util / n_episodes,
            mean_net_utility_controlled=ctrl_net_util / n_episodes,
            mean_post_sw2_utility_nonlethal=ctrl_nl_net_util / n_episodes,
        ),
        passed_staged_assay=passed_stage_a,
    )


def evaluate_evolved_d2_pairs(fresh_decompose_path: Path, *, max_pairs: int = 32, n_episodes: int = 32) -> dict:
    """Evaluate REAL evolved D2 tracker children vs parents on the V2 Stage B/C battery."""
    doc = load(fresh_decompose_path)
    payload = unseal(doc, "retrospect.decompose")
    pairs = payload["results"]["normal"].get("pairs")
    if not pairs:
        # Receipt saved without --details; replay donor/recipient words via fresh.json if unavailable.
        return dict(
            status="DETAILS_NOT_IN_RECEIPT",
            source_sha256=doc["sha256"],
            note="Pass a detailed decompose receipt or evaluate canonical evolved tracker archetypes.",
        )
    eligible = [p for p in pairs if p.get("gain") and p.get("trials")][:max_pairs]
    child_pass = parent_pass = 0
    child_inf = parent_inf = child_auto = parent_auto = child_nl = parent_nl = 0.0
    for idx, p in enumerate(eligible):
        cw, pw = p["gain"]["word"], p["gain"]["parent_word"]
        rc = evaluate_controller_battery(
            f"evolved_child_{idx}",
            dict(word=cw, role="evolved", classification=CLASSIFICATION_EVOLVED,
                 inside_evolving_population=True, description="natural evolved D2 tracker"),
            n_episodes=n_episodes, base_seed=2026122970 + idx * 100,
        )
        rp = evaluate_controller_battery(
            f"evolved_parent_{idx}",
            dict(word=pw, role="evolved_parent", classification=CLASSIFICATION_EVOLVED,
                 inside_evolving_population=True, description="immediate natural parent"),
            n_episodes=n_episodes, base_seed=2026122970 + idx * 100,
        )
        child_pass += int(rc["passed_staged_assay"])
        parent_pass += int(rp["passed_staged_assay"])
        child_inf += rc["contrasts"]["informative_acc"]
        parent_inf += rp["contrasts"]["informative_acc"]
        child_auto += rc["sampling"]["p_adapt_unconditional"]
        parent_auto += rp["sampling"]["p_adapt_unconditional"]
        child_nl += rc["sampling"]["p_adapt_controlled_nonlethal"]
        parent_nl += rp["sampling"]["p_adapt_controlled_nonlethal"]
    n = len(eligible)
    return dict(
        status="COMPLETE",
        source_sha256=doc["sha256"],
        pairs_evaluated=n,
        episodes_per_word=n_episodes,
        evolved_child_passed=child_pass,
        evolved_parent_passed=parent_pass,
        mean_informative_acc_child=child_inf / n if n else 0.0,
        mean_informative_acc_parent=parent_inf / n if n else 0.0,
        mean_p_adapt_auto_child=child_auto / n if n else 0.0,
        mean_p_adapt_auto_parent=parent_auto / n if n else 0.0,
        mean_p_adapt_nonlethal_child=child_nl / n if n else 0.0,
        mean_p_adapt_nonlethal_parent=parent_nl / n if n else 0.0,
    )


def _is_adaptive_rule(word: int) -> bool:
    seq = ((1, 1), (1, 1), (-1, 1), (1, -1), (1, -1), (-1, -1), (-1, 1), (-1, 1))
    state = ok = 0
    for cue, ps in seq:
        bit = 3 * state + 1 + cue
        g = (word >> bit) & 1
        net = -1 - g + g * (8 if cue == ps else -8)
        if g == int(cue == ps):
            ok += 1
        state = (word >> (12 + 4 * bit + 2 * (net > 0))) & 3
    return ok >= 6


def measure_accessibility_from_word(start_word: int, target_word: int, *, n_walks: int = 64, steps: int = 16, seed: int = 2026122940) -> dict:
    cf_t = d2m.canonical(target_word, "free")
    one_edit_hits = 0
    for b in range(60):
        nw = start_word ^ (1 << b)
        if b < 12 and ((nw >> (3 * (b // 3))) & 7 in (2, 5)):
            continue
        if d2m.canonical(nw, "free") == cf_t:
            one_edit_hits += 1
    rng = Random(seed)
    walk_hits = neutral_steps = 0
    for _ in range(n_walks):
        w = start_word
        cur_cf = d2m.canonical(w, "free")
        hit = (cur_cf == cf_t)
        for _ in range(steps):
            if hit:
                break
            b = rng.randrange(60)
            nw = w ^ (1 << b)
            if b < 12 and ((nw >> (3 * (b // 3))) & 7 in (2, 5)):
                continue
            new_cf = d2m.canonical(nw, "free")
            if new_cf == cf_t:
                hit = True
                w = nw
                break
            if new_cf == cur_cf:
                neutral_steps += 1
                w = nw
        if hit:
            walk_hits += 1
    return dict(
        exact_one_edit_neighbors=one_edit_hits,
        neutral_walks=n_walks,
        walk_steps=steps,
        walk_hits=walk_hits,
        total_neutral_steps=neutral_steps,
    )


def run_natural_v2_evolution(n_origins: int = 128, ticks: int = 1024, pop_size: int = 64, *, base_seed: int = 2026122950) -> dict:
    legal_pats = (0, 1, 3, 4, 6, 7)
    surviving = total_births = total_edits = 0
    origins_with_adaptive = origins_adaptive_terminal = terminal_passed_battery = 0
    diag_ctrls = build_diagnostic_controllers()
    wsls_cf = d2m.canonical(int(diag_ctrls["adaptive_wsls"]["word"]), "free")
    taster_cf = d2m.canonical(int(diag_ctrls["adaptive_taster"]["word"]), "free")
    tracker_cfs = {d2m.canonical(f"tracker:{s}", "free") for s in range(4)}
    wsls_origins = taster_origins = tracker_origins = 0

    for idx in range(n_origins):
        rng = Random(base_seed + idx)
        pop = []
        for _ in range(pop_size):
            a = legal_pats[rng.randrange(6)]
            b = legal_pats[rng.randrange(6)]
            code = rng.randrange(4096)
            g = (a + 8 * b) * 65
            for j in range(24):
                g |= ((code >> (j % 12)) & 1) << (12 + 2 * j)
            pop.append([g, 2 * rng.randrange(2) - 1, 0, 64])
        sch = ss.v2_schedule(base_seed + 100000 + idx, ticks, mode="irregular", switch_prob=0.05, blank_prob=0.10)
        seen_adapt = seen_wsls = seen_taster = seen_tracker = False
        for st in sch["steps"]:
            if not pop:
                break
            blank, pol = st["blank"], st["polarity"]
            kids = []
            survivors = []
            for g, _, state, energy in pop:
                cue = 0 if blank else (2 * rng.randrange(2) - 1)
                bit = 3 * state + 1 + cue
                gather = (g >> bit) & 1
                net = (-1 - gather) if cue == 0 else (-1 - gather + gather * (8 if cue == pol else -8))
                energy += net
                if energy <= 0:
                    continue
                next_state = (g >> (12 + 4 * bit + 2 * (net > 0))) & 3
                if energy >= 128:
                    energy -= 64
                    total_births += 1
                    cg = g
                    if rng.randrange(4) == 0:
                        bpos = rng.randrange(60)
                        cand = cg ^ (1 << bpos)
                        if bpos >= 12 or ((cand >> (3 * (bpos // 3))) & 7 not in (2, 5)):
                            cg = cand
                            total_edits += 1
                            if _is_adaptive_rule(cg):
                                seen_adapt = True
                            cf = d2m.canonical(cg, "free")
                            if cf == wsls_cf:
                                seen_wsls = True
                            if cf == taster_cf:
                                seen_taster = True
                            if cf in tracker_cfs:
                                seen_tracker = True
                    kids.append([cg, pol, 0, 64])
                survivors.append([g, pol, next_state, energy])
            pop = survivors
            for k in kids:
                if len(pop) < pop_size:
                    pop.append(k)
                else:
                    pop[rng.randrange(pop_size)] = k
        origins_with_adaptive += int(seen_adapt)
        wsls_origins += int(seen_wsls)
        taster_origins += int(seen_taster)
        tracker_origins += int(seen_tracker)
        if pop:
            surviving += 1
            if any(_is_adaptive_rule(c[0]) for c in pop):
                origins_adaptive_terminal += 1
            chosen = pop[rng.randrange(len(pop))][0]
            bat = evaluate_controller_battery(
                "evolved_sample",
                dict(word=str(chosen), role="evolved", classification=CLASSIFICATION_EVOLVED, description="random terminal survivor"),
                n_episodes=24, base_seed=base_seed + 500000 + idx * 100,
            )
            if bat["passed_staged_assay"]:
                terminal_passed_battery += 1

    return dict(
        classification=CLASSIFICATION_EVOLVED,
        schedule_mode="v2_irregular_deleaked",
        origins_assigned=n_origins,
        ticks=ticks,
        pop_size=pop_size,
        surviving_origins=surviving,
        survival_ci95=yield_bounds.interval(surviving, n_origins)["interval"],
        total_births=total_births,
        total_edits=total_edits,
        origins_ever_adaptive_probe=origins_with_adaptive,
        origins_ever_wsls=wsls_origins,
        origins_ever_taster=taster_origins,
        origins_ever_tracker=tracker_origins,
        origins_terminal_adaptive_probe=origins_adaptive_terminal,
        random_terminal_passed_full_battery=terminal_passed_battery,
    )


def summarize_stage_d_native_confidence() -> dict:
    """Summarize Wave 3 native <=6-row confidence baselines, calibration & abstention."""
    baselines = nc.build_diagnostic_baselines()
    panel_sets = {r: nc._generate_panels(r, 32, 2026122905) for r in nc.REGIMES}
    results = {}
    for name, spec in baselines.items():
        ev = nc.evaluate_subject(spec, panel_sets)
        reg = ev["regimes"]
        rc = reg["repeated_consistent"]["native_7action"]
        sc = reg["single_contradiction"]["native_7action"]
        su = reg["sustained_contradiction"]["native_7action"]
        cf = reg["costly_foraging"]
        results[name] = dict(
            rows=spec["rows"],
            diag=spec["diag"],
            classification=CLASSIFICATION_DIAGNOSTIC,
            inside_evolving_population=False,
            repeated_consistent_acc=rc["mean_accuracy"],
            good_patch_acc=rc["good_patch_accuracy"],
            spoiled_patch_acc=rc["spoiled_patch_accuracy"],
            abstention_rate_rc=rc["abstention_rate"],
            single_contradiction_bidir=sc["bidirectional_glitch_resistance"],
            single_contradiction_est_rate=sc["established_glitch_resistance_rate"],
            abstention_rate_sc=sc["abstention_rate"],
            sustained_contradiction_bidir=su["bidirectional_reversal"],
            sustained_contradiction_post_acc=su["mean_post_switch_accuracy"],
            sustained_contradiction_latency=su["mean_reversal_latency_ticks"],
            costly_foraging_net_energy=cf["mean_net_energy"],
            costly_foraging_good_init_net_e=cf["good_init_mean_net_energy"],
            costly_foraging_spoiled_init_net_e=cf["spoiled_init_mean_net_energy"],
            costly_foraging_alive=cf["alive_count"],
            meets_criteria=ev["meets_native_confidence_criteria"],
        )
    return dict(
        input_mode="native_energy",
        externally_supplied_computation=False,
        max_rows=nc.MAX_ROWS,
        panels_per_regime=32,
        diagnostic_baselines=results,
        wave3_evolved_screen_reference=dict(
            self_connections_true_qualifying="0/5137",
            self_connections_false_qualifying="0/3623",
            verdict="not_demonstrated",
        ),
    )


def build(*, n_episodes: int = 64, n_origins: int = 128, ticks: int = 1024, pop_size: int = 64,
          fresh_receipt_path: Path | None = None) -> dict:
    """Execute the complete Week 2 experience-seeking, sham-twin, non-lethal & confidence battery."""
    integer(n_episodes, 8, 256)
    integer(n_origins, 8, 512)
    integer(ticks, 64, 4096)
    integer(pop_size, 16, 256)

    sched_audit = audit_v2_schedule_suite(n_seeds=32, total_ticks=160)
    require(sched_audit["all_v2_passed"], "V2 schedule anti-leakage audit failed")
    require(not sched_audit["v1_regression"]["audit_passed"], "V1 leakage regression failed to fire")

    ctrls = build_diagnostic_controllers()
    stage_abc = {
        name: evaluate_controller_battery(name, info, n_episodes=n_episodes)
        for name, info in ctrls.items()
    }

    # Evaluate real evolved D2 tracker children & parents from fresh.json if supplied!
    evolved_pairs_eval = None
    if fresh_receipt_path is not None and fresh_receipt_path.exists():
        doc = load(fresh_receipt_path)
        if doc["schema"] == "eimf.retrospect.fresh.v1":
            fpay = unseal(doc, "retrospect.fresh")
            elig = [p for p in fpay["pairs"] if p.get("gain") and p.get("trials")][:32]
            c_pass = p_pass = 0
            c_inf = p_inf = c_auto = p_auto = c_nl = p_nl = 0.0
            for idx, pair in enumerate(elig):
                cw, pw = pair["gain"]["word"], pair["gain"]["parent_word"]
                rc = evaluate_controller_battery(
                    f"fresh_child_{idx}",
                    dict(word=cw, role="evolved", classification=CLASSIFICATION_EVOLVED,
                         inside_evolving_population=True, description="natural evolved D2 tracker"),
                    n_episodes=32, base_seed=2026122970 + idx * 100,
                )
                rp = evaluate_controller_battery(
                    f"fresh_parent_{idx}",
                    dict(word=pw, role="evolved_parent", classification=CLASSIFICATION_EVOLVED,
                         inside_evolving_population=True, description="immediate natural parent"),
                    n_episodes=32, base_seed=2026122970 + idx * 100,
                )
                c_pass += int(rc["passed_staged_assay"])
                p_pass += int(rp["passed_staged_assay"])
                c_inf += rc["contrasts"]["informative_acc"]
                p_inf += rp["contrasts"]["informative_acc"]
                c_auto += rc["sampling"]["p_adapt_unconditional"]
                p_auto += rp["sampling"]["p_adapt_unconditional"]
                c_nl += rc["sampling"]["p_adapt_controlled_nonlethal"]
                p_nl += rp["sampling"]["p_adapt_controlled_nonlethal"]
            n = len(elig)
            evolved_pairs_eval = dict(
                status="COMPLETE",
                source_schema=doc["schema"],
                source_sha256=doc["sha256"],
                pairs_evaluated=n,
                episodes_per_word=32,
                evolved_child_passed=c_pass,
                evolved_parent_passed=p_pass,
                mean_informative_acc_child=c_inf / n if n else 0.0,
                mean_informative_acc_parent=p_inf / n if n else 0.0,
                mean_p_adapt_auto_child=c_auto / n if n else 0.0,
                mean_p_adapt_auto_parent=p_auto / n if n else 0.0,
                mean_p_adapt_nonlethal_child=c_nl / n if n else 0.0,
                mean_p_adapt_nonlethal_parent=p_nl / n if n else 0.0,
            )
        else:
            evolved_pairs_eval = evaluate_evolved_d2_pairs(fresh_receipt_path)

    accessibility = {
        "always_a_to_wsls": measure_accessibility_from_word(int(ctrls["shortcut_always_a"]["word"]), int(ctrls["adaptive_wsls"]["word"])),
        "always_a_to_taster": measure_accessibility_from_word(int(ctrls["shortcut_always_a"]["word"]), int(ctrls["adaptive_taster"]["word"])),
        "always_a_to_tracker": measure_accessibility_from_word(int(ctrls["shortcut_always_a"]["word"]), int(ctrls["adaptive_tracker"]["word"])),
        "wsls_to_taster": measure_accessibility_from_word(int(ctrls["adaptive_wsls"]["word"]), int(ctrls["adaptive_taster"]["word"])),
        "wsls_to_tracker": measure_accessibility_from_word(int(ctrls["adaptive_wsls"]["word"]), int(ctrls["adaptive_tracker"]["word"])),
    }

    return dict(
        status="COMPLETE",
        schema=SCHEMA,
        schedule_audit=sched_audit,
        stages_abc_controllers=stage_abc,
        evolved_d2_pairs_v2=evolved_pairs_eval,
        stage_d_native_confidence=summarize_stage_d_native_confidence(),
        stage_e_accessibility=accessibility,
        stage_e_natural_evolution=run_natural_v2_evolution(n_origins=n_origins, ticks=ticks, pop_size=pop_size),
        execution_authority=False,
    )
