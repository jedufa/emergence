"""Unit tests for <=6-row evolutionary accessibility analysis."""
from __future__ import annotations

import math
import pytest

from examples.research.duet.eimf import sixrow_accessibility as sa


def test_enforce_sixrow_constraints():
    ok = sa.enforce_sixrow([[0] * 90, [0] * 90])
    assert ok == 6
    assert sa.expressed_locus_count(1) == 9
    assert sa.expressed_locus_count(6) == 69
    assert sa.total_locus_count(6) == 90

    with pytest.raises(ValueError):
        sa.enforce_sixrow([[0] * 10])  # only 1 strand
    with pytest.raises(ValueError):
        sa.enforce_sixrow([[], []])  # 0 rows
    with pytest.raises(ValueError):
        sa.enforce_sixrow([[0] * 112, [0] * 112])  # unsupported / >6 rows
    with pytest.raises(ValueError):
        sa.enforce_sixrow([[4] + [0] * 9, [0] * 10])  # allele out of [-3, 3]


def test_landscape_intermediates_and_paths():
    res = sa.build(samples_per_width=128, seed=7)
    assert res["schema"] == "eimf.sixrow-accessibility.v1"
    assert res["max_rows"] == 6
    assert res["zero_hidden_layers"] is True
    assert res["zero_external_tables"] is True

    ev = res["landscape"]["signed_evidence_gap"]
    assert ev["combinations"] == 343
    assert ev["solutions_odd_gap"] > 0
    assert ev["solutions_both_even_and_odd_gaps"] > 0
    assert ev["positive_loop_solutions"] == ev["solutions_both_even_and_odd_gaps"]
    assert ev["minimum_edits"] == 3
    assert ev["strict_reachable_solutions"] == []  # strict stalls at 5/6
    assert ev["all_single_edit_steps"]["neutral"] > 0
    assert ev["all_single_edit_steps"]["deleterious"] > 0
    assert ev["all_single_edit_steps"]["improving"] > 0
    assert ev["zero_single_edit_steps"].get("improving", 0) == 0

    # Cross-check existing accessibility/selection reuse.
    en = res["landscape"]["energy_difference_reuse"]
    assert en["combinations"] == 343
    assert en["solutions"] == 18
    assert en["minimum_edits"] == 3
    assert en["strict_eventual_probability"] == 0
    assert en["ties_expected_attempts"] > 0


def test_initial_mechanisms_and_robustness():
    init = sa.analyze_random_initial_mechanisms(samples_per_width=128, seed=11)
    assert set(init["by_rows"].keys()) == {"1", "2", "4", "6"}
    for k, row in init["by_rows"].items():
        assert row["rows"] <= 6
        assert row["samples"] == 128
        assert 0.0 <= row["retains_rate"] <= 1.0
        assert 0.0 <= row["solves_rate"] <= 1.0

    rob = sa.analyze_mutational_robustness()
    by_wz = rob["by_width_and_zygosity"]
    assert len(by_wz) == 12  # rows 1..6 x (het, buffered_sign_duplex)
    assert rob["homozygote_motor_overdose"]["solves"] is False
    assert rob["homozygote_motor_overdose"]["offset_magnitude"] == 192
    # Buffered sign-duplex preserves motor=+1 while buffering sense & loop via sign().
    for r in range(1, 7):
        het = by_wz[f"rows_{r}_heterozygote"]
        buf = by_wz[f"rows_{r}_buffered_sign_duplex"]
        assert buf["neutral_robustness"] > het["neutral_robustness"]
        assert het["deleterious_edits"] > 0
        # Wider rows dilute expressed edits across uninvolved rows (higher total robustness).
        if r > 1:
            prev_het = by_wz[f"rows_{r - 1}_heterozygote"]
            assert het["neutral_robustness"] > prev_het["neutral_robustness"]


def test_inheritance_and_recombination_loss():
    inh = sa.analyze_inheritance_and_recombination()
    seg = inh["mendelian_segregation"]
    assert math.isclose(seg["het_x_naive"]["retention_rate"], 0.5)
    assert math.isclose(seg["het_x_naive"]["loss_rate"], 0.5)
    assert math.isclose(seg["hom_x_naive_f1"]["retention_rate"], 1.0)
    # In het x het: 25% (0,0) lost + 25% (S,S) motor overdose (offset ±192 > 112) = 50% retention!
    assert math.isclose(seg["het_x_het"]["retention_rate"], 0.5)
    assert math.isclose(seg["het_x_het"]["overdose_loss_rate"], 0.25)
    assert math.isclose(seg["opposing_het_x_het"]["loss_rate"], 0.5)

    xo = inh["single_point_crossover_row0"]
    assert xo["het_x_naive"]["loss_rate"] > 0.5
    assert xo["complementary_partials_x_partials"]["retention_rate"] > 0.0
    assert xo["complementary_partials_x_partials"]["loss_rate"] > 0.5
    assert xo["het_x_het"]["loss_rate"] > 0.25


def test_mutation_opportunities_and_diagnostic_only_tag():
    opp = sa.analyze_mutation_opportunities()
    by_rows = opp["by_rows"]
    assert [r["rows"] for r in by_rows] == [1, 2, 3, 4, 5, 6]
    # Per-birth hit probability drops strictly as row count rises from 1 to 6.
    rates = [r["per_birth_hit_3locus_expressed"] for r in by_rows]
    assert all(rates[i] > rates[i + 1] for i in range(5))
    assert math.isclose(by_rows[0]["per_birth_hit_3locus_expressed"], 0.125 * 3 / 9)
    assert math.isclose(by_rows[5]["per_birth_hit_3locus_expressed"], 0.125 * 3 / 69)
    # Per-expressed-locus target hit rate stays invariant across row widths.
    locus_rates = [r["per_expressed_locus_hit_3locus"] for r in by_rows]
    assert all(math.isclose(r, locus_rates[0]) for r in locus_rates)
    # Background load grows monotonically with row width.
    loads = [r["per_expressed_locus_background_load"] for r in by_rows]
    assert all(loads[i] < loads[i + 1] for i in range(5))

    diag = opp["diagnostic_only_state_table"]
    assert diag["diagnostic_only"] is True
    assert diag["inside_evolving_population"] is False
    assert [t["states"] for t in diag["tables"]] == [2, 4]
    assert all(t["diagnostic_only"] is True and not t["inside_evolving_population"] for t in diag["tables"])
    assert diag["tables"][0]["active_entries"] == 24
    assert diag["tables"][1]["active_entries"] == 48
