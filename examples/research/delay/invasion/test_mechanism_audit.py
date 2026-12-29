"""Bounded CPU tests for W32 delay/invasion mechanism_audit.py."""
from __future__ import annotations

import shutil

import pytest

from examples.research.delay.invasion import mechanism_audit as ma


pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="requires g++ C++20 compiler")


def test_fresh_seeds_disjoint_from_historical_panel():
    historical = {800000001} | {800100011 + 2017 * i for i in range(80)}
    assert not (set(ma.FRESH_SEEDS) & historical)


def test_autopilot_ranking_audit_readonly():
    audit = ma.audit_autopilot_ranking()
    assert audit["historical_rankings_modified"] is False
    assert audit["universal_scalar_fitness_substituted"] is False
    assert all(f["exists"] and f["matched"] == f["expected"] for f in audit["findings"])


def test_reciprocal_polarity_zygosity_and_capacity_audit():
    # Single fresh origin, bounded horizon 1800 (< 3s single-threaded in C++ -O3)
    seeds = (805000017,)
    specs = ma.default_specs(seeds=seeds, horizon=1800)
    rows = ma.run_specs(specs)
    assert len(rows) == len(specs)

    by_key = {(r["experiment"], r["resident"], r["invader"], r["zygosity"], r["birth_cap"], r["min_energy"]): r for r in rows}

    # Exact death-cause accounting & non-negative conservation invariants
    for r in rows:
        assert r["deaths_energy"] + r["deaths_health"] + r["deaths_age"] + r["deaths_reused_non_age"] == r["deaths"]
        # kBirth is gated on tick entry, so a single tick below birth_cap may overshoot by simultaneous pairs
        if r["birth_cap"] == 512:
            assert r["alive"] <= 512
        else:
            assert r["alive"] <= r["birth_cap"] + 32
        assert 0.0 <= r["frequency"] <= 1.0
        if r["resident"] != r["invader"] and r["alive"] > 0:
            assert r["invader_copies"] + r["resident_copies"] == 2 * r["alive"]
        assert r["breeder_n"] <= r["births"]
        assert r["completed_n"] <= r["births"]

    # First donor == minimal on every core counter under frozen background
    tag = by_key["core_viable", "blank", "tag", "hom", 512, 30]
    cut = by_key["core_viable", "blank", "cut", "hom", 512, 30]
    minimal = by_key["core_viable", "blank", "minimal", "hom", 512, 30]
    first = by_key["core_viable", "blank", "first", "hom", 512, 30]
    for k in ("alive", "invader_copies", "births", "breeders", "deaths", "direct_credits", "good", "bad", "earned", "lost"):
        assert tag[k] == cut[k]
        assert minimal[k] == first[k]

    # Core anomaly reproduced: minimal beats tag in frequency, direct credits, and net intake, yet fewer breeders
    assert minimal["frequency"] > 0.5 > tag["frequency"]
    assert minimal["parent_credits_per_founder"] > tag["parent_credits_per_founder"]
    assert minimal["net_intake"] > tag["net_intake"]
    assert minimal["breeders"] < tag["breeders"]

    # Reversed polarity symmetry: +minimal fails under mapping=-1 while -minimal invades
    pos_rev = by_key["polarity_rev", "blank", "minimal", "hom", 512, 30]
    neg_rev = by_key["polarity_rev", "blank", "neg_minimal", "hom", 512, 30]
    assert neg_rev["frequency"] > 0.5 > pos_rev["frequency"]

    # Direct reciprocal competition rows ran with valid allele conservation
    rec_12 = by_key["reciprocal", "first", "second", "hom", 512, 30]
    rec_21 = by_key["reciprocal", "second", "first", "hom", 512, 30]
    assert rec_12["alive"] > 0 and rec_21["alive"] > 0

    # Capacity intervention caps birth entry cleanly at 320 (single-tick overshoot bounded)
    cap_tag = by_key["capacity_320", "blank", "tag", "hom", 320, 30]
    cap_min = by_key["capacity_320", "blank", "minimal", "hom", 320, 30]
    assert cap_tag["alive"] <= 320 + 32 and cap_min["alive"] <= 320 + 32
    assert cap_tag["density"] < tag["density"]

    # Matched zygosity: 32 het founders vs 16 hom founders both start with 32 copies
    het_min = by_key["zygosity", "blank", "minimal", "het", 512, 30]
    assert het_min["frequency"] > 0.0
