"""Regression tests for V1 timing leakage and V2 decoupled signed-marker schedules."""
from __future__ import annotations

import pytest

from examples.research.duet.eimf.signed_schedule import (
    SCHEMA,
    V2_MODES,
    audit_leakage,
    clopper_pearson_ci,
    toggle_on_blank_accuracy,
    v1_phase,
    v1_schedule,
    v2_schedule,
)


def test_v1_phase_matches_controller_hpp_fixture():
    # Matches examples/research/duet/shared/test_controller.cpp (gaps = {1, 7, 256}).
    gaps = (1, 7, 256)
    reverse = False
    for tick in range(1024):
        blank, rev = v1_phase(gaps, tick)
        assert rev is reverse
        assert blank is (tick % 267 in (1, 9, 266))
        if blank:
            reverse = not reverse
    assert v1_phase(gaps, 1) == (True, False)
    assert v1_phase(gaps, 2) == (False, True)
    assert v1_phase(gaps, 3) == (False, True)
    assert v1_phase(gaps, 9) == (True, True)
    assert v1_phase(gaps, 10) == (False, False)


def test_v1_toggle_on_blank_achieves_100pct_on_3442_signed_marker_probes():
    # Regression fixture reproducing the directive's 3,442 signed-marker probe shortcut.
    gap_ticks = (3, 5, 2, 11)
    # Period = 4 + 6 + 3 + 12 = 25 ticks (21 non-blank, 4 blank per cycle).
    # 163 cycles -> 3,423 non-blank probes; + 19 non-blank ticks in partial cycle -> 3,442 probes.
    sched = v1_schedule(gap_ticks=gap_ticks, total_ticks=4097, seed=7)
    res = toggle_on_blank_accuracy(sched["steps"], initial_state=0)
    assert res["n_non_blank"] == 3442
    assert res["n_non_blank_correct"] == 3442
    assert res["non_blank_accuracy"] == 1.0
    assert res["n_correct"] == res["n_total"]
    assert res["accuracy"] == 1.0
    assert res["blanks_followed_by_switch"] == res["n_blanks"]
    assert res["switches_preceded_by_blank"] == res["n_switches"]
    assert res["shortcut_detected"] is True
    assert res["consistent_with_chance"] is False


def test_v1_schedule_fails_leakage_audit():
    schedules = [v1_schedule((3, 5, 2, 11), total_ticks=256, seed=s) for s in range(8)]
    audit = audit_leakage(schedules)
    assert audit["passed"] is False
    assert "prev_blank->switched" in audit["leaked_pairs"]
    assert "blank_parity->polarity" in audit["leaked_pairs"]
    assert audit["pairs"]["prev_blank->switched"]["pearson_r"] == pytest.approx(1.0)
    assert audit["pairs"]["blank_parity->polarity"]["pearson_r"] == pytest.approx(-1.0)


@pytest.mark.parametrize("mode", V2_MODES)
def test_v2_schedule_contract_and_determinism(mode: str):
    a = v2_schedule(seed=101, total_ticks=128, mode=mode)
    b = v2_schedule(seed=101, total_ticks=128, mode=mode)
    assert a == b
    assert a["schema"] == SCHEMA
    assert a["mode"] == mode
    assert a["initial_polarity"] in (-1, 1)
    assert len(a["steps"]) == 128
    assert len(a["sha256"]) == 64

    prev_pol = a["initial_polarity"]
    for idx, step in enumerate(a["steps"]):
        assert set(step) == {"tick", "blank", "polarity", "switched", "cue_sign", "marker_rank"}
        assert step["tick"] == idx
        assert step["polarity"] in (-1, 1)
        assert 0 <= step["marker_rank"] <= 1023
        expected_cue = 0 if step["blank"] else (-1 if step["marker_rank"] < 512 else 1)
        assert step["cue_sign"] == expected_cue
        assert step["switched"] is (idx > 0 and step["polarity"] != prev_pol)
        prev_pol = step["polarity"]

    assert a["switch_ticks"] == [s["tick"] for s in a["steps"] if s["switched"]]
    assert a["blank_ticks"] == [s["tick"] for s in a["steps"] if s["blank"]]
    if mode in ("blanks_no_reversal", "steady"):
        assert a["switch_ticks"] == []
    if mode in ("reversals_no_blank", "steady"):
        assert a["blank_ticks"] == []


def test_v2_unseen_irregular_disjoint_and_respects_dwell_range():
    reg = v2_schedule(seed=42, total_ticks=400, mode="irregular", dwell_range=(10, 20))
    uns = v2_schedule(seed=42, total_ticks=400, mode="unseen_irregular", dwell_range=(10, 20))
    assert reg["sha256"] != uns["sha256"]
    sw = uns["switch_ticks"]
    assert len(sw) >= 10
    assert 1 <= sw[0] <= 20
    for a, b in zip(sw, sw[1:]):
        assert 10 <= b - a <= 20


@pytest.mark.parametrize("mode", V2_MODES)
def test_toggle_on_blank_fails_to_chance_on_all_v2_modes(mode: str):
    n_correct = 0
    n_total = 0
    n_nb_correct = 0
    n_nb = 0
    polarities = set()
    for seed in range(120):
        sched = v2_schedule(
            seed=1000 + seed,
            total_ticks=160,
            mode=mode,
            switch_prob=0.04,
            blank_prob=0.08,
            dwell_range=(8, 32),
        )
        polarities.add(sched["initial_polarity"])
        res = toggle_on_blank_accuracy(sched["steps"], initial_state=0)
        n_correct += res["n_correct"]
        n_total += res["n_total"]
        n_nb_correct += res["n_non_blank_correct"]
        n_nb += res["n_non_blank"]
    assert polarities == {-1, 1}
    acc = n_correct / n_total
    nb_acc = n_nb_correct / n_nb
    ci_lo, ci_hi = clopper_pearson_ci(n_correct, n_total)
    assert 0.45 <= acc <= 0.55, f"mode={mode} acc={acc:.4f} ci=({ci_lo:.4f},{ci_hi:.4f})"
    assert 0.45 <= nb_acc <= 0.55, f"mode={mode} nb_acc={nb_acc:.4f}"


def test_audit_leakage_passes_clean_v2_schedules_with_independent_metadata():
    schedules = []
    metadata = []
    for seed in range(80):
        sched = v2_schedule(seed=2000 + seed, total_ticks=120, mode="irregular")
        schedules.append(sched)
        metadata.append(
            {
                "uid": 1000 + seed,
                "stock": [((seed * 31 + t * 17) % 100) for t in range(120)],
                "location": [((seed * 13 + t * 7) % 1024) for t in range(120)],
            }
        )
    audit = audit_leakage(schedules, metadata=metadata)
    assert audit["missing_features"] == []
    assert audit["passed"] is True, f"unexpected leaks: {audit['leaked_pairs']}"
    assert audit["leaked_features"] == []


@pytest.mark.parametrize("feature", ["age", "uid", "tick_parity", "blank_parity", "stock", "location"])
def test_audit_leakage_detects_planted_leak(feature: str):
    schedules = []
    metadata = []
    for seed in range(40):
        sched = v2_schedule(seed=3000 + seed, total_ticks=80, mode="irregular")
        schedules.append(sched)
        steps = sched["steps"]
        meta: dict = {
            "uid": 500 + seed,
            "stock": [((seed * 29 + t * 11) % 64) for t in range(len(steps))],
            "location": [((seed * 19 + t * 5) % 1024) for t in range(len(steps))],
        }
        if feature == "uid":
            # Tie schedule-level uid to initial polarity on steady schedules below.
            pass
        elif feature == "age":
            meta["age"] = [100 + t if s["polarity"] > 0 else t for t, s in enumerate(steps)]
        elif feature == "tick_parity":
            meta["tick_parity"] = [1 if s["polarity"] > 0 else 0 for s in steps]
        elif feature == "blank_parity":
            meta["blank_parity"] = [1 if s["polarity"] > 0 else 0 for s in steps]
        elif feature == "stock":
            meta["stock"] = [50 if s["polarity"] > 0 else 5 for s in steps]
        elif feature == "location":
            # Nonlinear parity-encoded location leak (Pearson r ≈ 0 for symmetric mapping).
            meta["location"] = [(2 * k if s["polarity"] > 0 else 2 * k + 1) for k, s in enumerate(steps)]
        metadata.append(meta)

    if feature == "uid":
        schedules = [v2_schedule(seed=4000 + seed, total_ticks=40, mode="steady") for seed in range(60)]
        metadata = [
            {
                "uid": 1000 + seed if sc["initial_polarity"] > 0 else seed,
                "stock": 10,
                "location": seed % 16,
            }
            for seed, sc in enumerate(schedules)
        ]

    audit = audit_leakage(schedules, metadata=metadata)
    assert audit["passed"] is False
    assert f"{feature}->polarity" in audit["leaked_pairs"]
    assert feature in audit["leaked_features"]


def test_audit_leakage_detects_nonlinear_stock_leak():
    schedules = [v2_schedule(seed=5000 + s, total_ticks=80, mode="irregular") for s in range(30)]
    metadata = []
    for s, sc in enumerate(schedules):
        metadata.append(
            {
                "uid": s,
                "location": s % 32,
                # Mean stock is equal (0) for both polarities, variance differs cleanly.
                "stock": [(-10 if t % 2 else 10) if st["polarity"] > 0 else 0 for t, st in enumerate(sc["steps"])],
            }
        )
    audit = audit_leakage(schedules, metadata=metadata)
    assert audit["passed"] is False
    assert "stock->polarity" in audit["leaked_pairs"]
    assert abs(audit["pairs"]["stock->polarity"]["pearson_r"]) < 0.05


def test_v2_schedule_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        v2_schedule(seed=1, total_ticks=10, mode="unknown")
    with pytest.raises(ValueError):
        v2_schedule(seed=1, total_ticks=10, switch_prob=1.5)
    with pytest.raises(ValueError):
        v2_schedule(seed=1, total_ticks=10, initial_polarity=0)
    with pytest.raises(ValueError):
        v2_schedule(seed=1, total_ticks=10, dwell_range=(16, 8))
    with pytest.raises(ValueError):
        v1_schedule(gap_ticks=(), total_ticks=10)
