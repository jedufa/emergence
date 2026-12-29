"""Evolutionary accessibility strictly within the six-row W32 brain constraint.

Measures initial mechanisms, partial intermediates, single- and multi-edit
mutational paths, neutral vs deleterious steps, mutational robustness,
diploid inheritance/recombination loss, and matched per-birth vs
per-expressed-locus mutation opportunities.

Any 2-state or 4-state lookup-table comparison is strictly separated and
tagged ``diagnostic_only=True``; evolving circuits are strictly enforced to
satisfy ``1 <= rows <= 6`` with zero hidden layers and zero external tables.
"""
from __future__ import annotations

from collections import Counter, deque
from itertools import product
import math
from random import Random

from . import accessibility as access
from . import selection
from .records import digest, integer, require

SCHEMA = "eimf.sixrow-accessibility.v1"
MAX_ROWS = 6
# Exact W32 diploid strand layout from examples/research/duet/autopilot/lifetime/persistence.py.
OFFSETS = (0, 10, 22, 36, 52, 70, 90)
ALLELE_MIN = -3
ALLELE_MAX = 3
STATE_CLIP = 1023
GAIN = 96
REST = 0
GATHER = 5
CUES_THRESHOLD = (-16, 0, 16)
EVIDENCE_SCALE = 127
# Signed-evidence + blank-gap probe: after positive (+1) or negative (-1)
# evidence followed by a neutral blank gap (0), anchors stay fixed while
# middle cue 0 shifts between gather (5) and rest (0).
EVIDENCE_SEQUENCES = (
    (EVIDENCE_SCALE, EVIDENCE_SCALE, 0, 0, 0, 0, 0),
    (-EVIDENCE_SCALE, -EVIDENCE_SCALE, 0, 0, 0, 0, 0),
)
EVIDENCE_GOAL = ((REST, GATHER, GATHER), (REST, REST, GATHER))


def sign(value: int) -> int:
    return int(value > 0) - int(value < 0)


def clip_state(value: int) -> int:
    return max(-STATE_CLIP, min(STATE_CLIP, value))


def clip_allele(value: int) -> int:
    return max(ALLELE_MIN, min(ALLELE_MAX, value))


def expressed_locus_count(rows: int) -> int:
    """Count expressed loci per strand for a W32 controller of width ``rows``."""
    integer(rows, 1, MAX_ROWS)
    # Per row i: 1 sensory (offset 0) + 7 motor (offsets 2..8) + (i+1) recurrent (9+2j).
    return sum(9 + i for i in range(rows))


def total_locus_count(rows: int) -> int:
    integer(rows, 1, MAX_ROWS)
    return OFFSETS[rows]


def is_expressed_offset(local_offset: int) -> bool:
    return local_offset == 0 or (2 <= local_offset < 9) or (local_offset >= 9 and local_offset % 2 == 1)


def enforce_sixrow(strands: tuple[tuple[int, ...], tuple[int, ...]] | list[list[int]]) -> int:
    """Verify exact W32 diploid two-strand encoding with strictly <= 6 rows."""
    require(len(strands) == 2, "diploid controller requires exactly two strands")
    lengths = [len(s) for s in strands]
    require(all(length in OFFSETS for length in lengths), "unsupported W32 strand length")
    rows = OFFSETS.index(max(lengths))
    require(1 <= rows <= MAX_ROWS, f"controller rows must satisfy 1 <= rows <= {MAX_ROWS}, got {rows}")
    for strand in strands:
        for allele in strand:
            integer(allele, ALLELE_MIN, ALLELE_MAX)
    return rows


def decode_summed_genes(strands: list[list[int]] | tuple[tuple[int, ...], tuple[int, ...]]) -> tuple[int, list[int]]:
    rows = enforce_sixrow(strands)
    width = OFFSETS[rows]
    genes = [sum(s[i] for s in strands if i < len(s)) for i in range(width)]
    return rows, genes


def step_hidden(genes: list[int], state: list[int], x: int) -> list[int]:
    rows = len(state)
    out = []
    for i, start in enumerate(OFFSETS[:rows]):
        total = sign(genes[start]) * x
        total += sum(sign(genes[start + 9 + 2 * j]) * state[j] for j in range(i + 1))
        out.append(clip_state(total))
    return out


def motor_offsets(genes: list[int], state: list[int], gain: int = GAIN) -> list[int]:
    rows = len(state)
    return [
        gain * sum(sign(state[i]) * genes[OFFSETS[i] + 2 + a] for i in range(rows))
        for a in range(7)
    ]


def winner(scores: list[int]) -> int:
    """Deterministic lowest-action-index tie-breaking matching native W32."""
    return scores.index(max(scores))


def fixed_bases() -> list[list[int]]:
    """Engineered basal scores matching access.py (rest=0, others=-32, gather=7*x)."""
    return [[0, -32, -32, -32, -32, 7 * x, -32] for x in CUES_THRESHOLD]


def evaluate_strands(
    strands: list[list[int]] | tuple[tuple[int, ...], tuple[int, ...]],
    sequences: tuple[tuple[int, ...], ...] = EVIDENCE_SEQUENCES,
    goal: tuple[tuple[int, ...], ...] = EVIDENCE_GOAL,
    bases: list[list[int]] | None = None,
) -> dict:
    """Evaluate a <=6-row diploid circuit on two signed input sequences + 3 cues."""
    rows, genes = decode_summed_genes(strands)
    base = fixed_bases() if bases is None else bases
    states = []
    winners = []
    for seq in sequences:
        h = [0] * rows
        for x in seq:
            h = step_hidden(genes, h, x)
        states.append(tuple(h))
        offset = motor_offsets(genes, h)
        winners.append(tuple(winner([b + v for b, v in zip(row, offset, strict=True)]) for row in base))
    winners_t = tuple(winners)
    correct = sum(
        a == b
        for row, target in zip(winners_t, goal, strict=True)
        for a, b in zip(row, target, strict=True)
    )
    switches = winners_t[0][1] != winners_t[1][1]
    solves = winners_t == goal
    # Verify persistence: final state signs remain nonzero and opposite across histories.
    retains = any(sign(states[0][i]) != sign(states[1][i]) and sign(states[0][i]) != 0 for i in range(rows))
    return dict(
        rows=rows,
        states=states,
        winners=winners_t,
        correct=correct,
        switches=switches,
        solves=solves,
        retains_distinct_sign=retains,
    )


def _three_locus_strands(alleles: tuple[int, int, int], rows: int = 1, copies: int = 1) -> list[list[int]]:
    integer(rows, 1, MAX_ROWS)
    require(copies in (1, 2), "copies must be 1 (heterozygote) or 2 (homozygote)")
    width = OFFSETS[rows]
    s = [0] * width
    s[0], s[9], s[7] = alleles  # sense, self-loop, gather motor
    return [s[:], s[:] if copies == 2 else [0] * width]


def _classify_intermediate(alleles: tuple[int, int, int], result: dict) -> str:
    sense, loop, motor = alleles
    if result["solves"]:
        return "full_solution"
    if alleles == (0, 0, 0):
        return "zero"
    if result["switches"]:
        return "partial_inverted"
    if sense != 0 and loop != 0 and motor == 0:
        return "partial_silent_memory"
    if sense != 0 and loop == 0 and motor != 0:
        return "partial_reactive_no_retention"
    if sense != 0 and loop == 0 and motor == 0:
        return "partial_sense_only"
    if sense == 0 and loop == 0 and motor != 0:
        return "partial_motor_bias_only"
    if sense == 0 and loop != 0:
        return "partial_unconnected_loop"
    return "partial_other"


def analyze_three_locus_landscape() -> dict:
    """Exhaustive 343-state landscape for BOTH signed-evidence+gap and energy-diff tasks."""
    # Task 1: signed-evidence + 5-tick blank gap (within 1 row <= 6 rows).
    ev_grid = {}
    ev_classes = Counter()
    for alleles in product(range(ALLELE_MIN, ALLELE_MAX + 1), repeat=3):
        res = evaluate_strands(_three_locus_strands(alleles, rows=1, copies=1), EVIDENCE_SEQUENCES, EVIDENCE_GOAL)
        cls = _classify_intermediate(alleles, res)
        ev_classes[cls] += 1
        ev_grid[alleles] = dict(alleles=alleles, classification=cls, **res)

    # Shortest paths and single-edit step classification from zero (0,0,0).
    start = (0, 0, 0)
    queue = deque([start])
    dist = {start: 0}
    path_counts = Counter({start: 1})
    parent = {}
    while queue:
        g = queue.popleft()
        for i, delta in product(range(3), (-1, 1)):
            child = list(g)
            child[i] = clip_allele(child[i] + delta)
            c = tuple(child)
            if c == g:
                continue
            if c not in dist:
                dist[c] = dist[g] + 1
                parent[c] = g
                queue.append(c)
            if dist[c] == dist[g] + 1:
                path_counts[c] += path_counts[g]

    solutions = [g for g, v in ev_grid.items() if v["solves"]]
    require(len(dist) == len(ev_grid) and solutions, "disconnected grid or missing signed-evidence solution")
    min_edits = min(dist[g] for g in solutions)
    nearest = [g for g in solutions if dist[g] == min_edits]
    # Note: distinguish loop=+1 (persists across odd/even gaps) vs loop=-1 (oscillates on gaps).
    example_path = [nearest[0]]
    while example_path[-1] != start:
        example_path.append(parent[example_path[-1]])
    example_path.reverse()

    # Step classification over ALL legal single-edit proposals across the 343-state domain.
    step_counts = Counter()
    zero_step_counts = Counter()
    for g, info in ev_grid.items():
        for i, delta in product(range(3), (-1, 1)):
            child = list(g)
            child[i] = clip_allele(child[i] + delta)
            c = tuple(child)
            if c == g:
                kind = "clamped"
            elif ev_grid[c]["correct"] > info["correct"]:
                kind = "improving"
            elif ev_grid[c]["correct"] == info["correct"]:
                kind = "neutral"
            else:
                kind = "deleterious"
            step_counts[kind] += 1
            if g == start:
                zero_step_counts[kind] += 1

    # Multi-edit path distribution (shortest paths grouped by length d = 3, 4).
    by_distance = Counter(dist[g] for g in solutions)
    # Verify exact energy-diff task via existing accessibility & selection modules (no duplication!).
    energy_access = access._landscape()
    energy_selection = selection.build()

    # Notice: verify loop sign difference between energy-diff (loop=-1) and blank-gap persistence (loop=+1).
    pos_loop_solves = sum(1 for g in solutions if g[1] > 0)
    neg_loop_solves = sum(1 for g in solutions if g[1] < 0)

    # First-passage under strict vs ties vs unselected on the signed-evidence+gap landscape.
    # Verify strict improvement stalls at 5/6 (0 reachable solutions) just like selection.py.
    def strict_reachable():
        q = deque([start])
        seen = {start}
        while q:
            g = q.popleft()
            for i, delta in product(range(3), (-1, 1)):
                child = list(g)
                child[i] = clip_allele(child[i] + delta)
                c = tuple(child)
                if ev_grid[c]["correct"] > ev_grid[g]["correct"] and c not in seen:
                    seen.add(c)
                    q.append(c)
        return sorted(g for g in seen if ev_grid[g]["solves"])

    # Also verify solution count with even (6-tick) vs odd (5-tick) blank gaps:
    even_gap_seqs = ((EVIDENCE_SCALE, EVIDENCE_SCALE, 0, 0, 0, 0, 0, 0),
                     (-EVIDENCE_SCALE, -EVIDENCE_SCALE, 0, 0, 0, 0, 0, 0))
    ev_both_gaps_solves = [
        g for g in solutions
        if evaluate_strands(_three_locus_strands(g, rows=1, copies=1), even_gap_seqs, EVIDENCE_GOAL)["solves"]
    ]

    return dict(
        signed_evidence_gap=dict(
            rows=1,
            combinations=len(ev_grid),
            classes=dict(sorted(ev_classes.items())),
            solutions_odd_gap=len(solutions),
            solutions_both_even_and_odd_gaps=len(ev_both_gaps_solves),
            positive_loop_solutions=pos_loop_solves,
            negative_loop_solutions=neg_loop_solves,
            minimum_edits=min_edits,
            shortest_paths=sum(path_counts[g] for g in nearest),
            solutions_by_edit_distance={str(k): v for k, v in sorted(by_distance.items())},
            example_path=[
                dict(alleles=list(g), correct=ev_grid[g]["correct"], classification=ev_grid[g]["classification"])
                for g in example_path
            ],
            all_single_edit_steps=dict(sorted(step_counts.items())),
            zero_single_edit_steps=dict(sorted(zero_step_counts.items())),
            strict_reachable_solutions=strict_reachable(),
            landscape_sha256=digest(list(ev_grid.values())),
        ),
        energy_difference_reuse=dict(
            rows=1,
            combinations=energy_access["combinations"],
            solutions=energy_access["solutions"],
            minimum_edits=energy_access["minimum_edits"],
            shortest_paths=energy_access["shortest_paths"],
            strict_eventual_probability=energy_selection["rules"]["strict"]["eventual_probability"],
            ties_expected_attempts=energy_selection["rules"]["ties"]["expected_attempts"],
            unselected_expected_attempts=energy_selection["rules"]["unselected"]["expected_attempts"],
            landscape_sha256=energy_access["landscape_sha256"],
        ),
    )


def analyze_random_initial_mechanisms(samples_per_width: int = 256, seed: int = 20261229) -> dict:
    """Measure prevalence of useful initial mechanisms across row widths 1..6."""
    integer(samples_per_width, 64, 4096)
    rng = Random(seed)
    results = {}
    for rows in (1, 2, 4, 6):
        width = OFFSETS[rows]
        counts = Counter()
        for _ in range(samples_per_width):
            # Sparse random initialization over [-3, 3] (50% zero, 50% uniform nonzero)
            # representing modest genetic variation without biasing toward solutions.
            strands = [
                [0 if rng.random() < 0.5 else rng.choice((-3, -2, -1, 1, 2, 3)) for _ in range(width)]
                for _ in range(2)
            ]
            res = evaluate_strands(strands, EVIDENCE_SEQUENCES, EVIDENCE_GOAL)
            counts["total"] += 1
            counts["retains_distinct_sign"] += int(res["retains_distinct_sign"])
            counts["switches_middle"] += int(res["switches"])
            counts["solves"] += int(res["solves"])
            counts["correct_ge_5"] += int(res["correct"] >= 5)
            counts["correct_eq_6"] += int(res["correct"] == 6)
        results[str(rows)] = dict(
            rows=rows,
            expressed_loci_per_strand=expressed_locus_count(rows),
            total_loci_per_strand=total_locus_count(rows),
            samples=samples_per_width,
            retains_distinct_sign=counts["retains_distinct_sign"],
            switches_middle=counts["switches_middle"],
            solves=counts["solves"],
            correct_ge_5=counts["correct_ge_5"],
            correct_eq_6=counts["correct_eq_6"],
            retains_rate=counts["retains_distinct_sign"] / samples_per_width,
            switches_rate=counts["switches_middle"] / samples_per_width,
            solves_rate=counts["solves"] / samples_per_width,
        )
    return dict(seed=seed, samples_per_width=samples_per_width, by_rows=results)


def analyze_mutational_robustness() -> dict:
    """Single-edit mutational robustness across row widths 1..6 and diploid buffering.

    Note: a homozygous ``(1, 1, 1) + (1, 1, 1)`` genotype produces ``motor = +2``
    (offset ``±192 > 112``), breaking both anchors via diploid motor overdose.
    We therefore compare ``heterozygote`` ``(1, 1, 1) + (0, 0, 0)`` against
    ``buffered_sign_duplex`` ``(1, 1, 1) + (1, 1, 0)`` (which doubles the
    ``sign``-expressed sensory and loop alleles while keeping ``motor = +1``),
    and explicitly record ``homozygote_overdose`` status separately.
    """
    alleles = (1, 1, 1)  # minimal signed-evidence + persistent gap solution
    rows_summary = {}
    for rows in range(1, MAX_ROWS + 1):
        width = OFFSETS[rows]
        het_strands = _three_locus_strands(alleles, rows=rows, copies=1)
        buf_b = [0] * width
        buf_b[0], buf_b[9] = 1, 1  # doubles sign-expressed sense & loop, preserves motor=+1
        buf_strands = [het_strands[0][:], buf_b]
        for label, strands in (("heterozygote", het_strands), ("buffered_sign_duplex", buf_strands)):
            base_res = evaluate_strands(strands, EVIDENCE_SEQUENCES, EVIDENCE_GOAL)
            require(base_res["solves"], f"base solution failed verification for {label} rows={rows}")
            counts = Counter()
            for side in (0, 1):
                for site in range(width):
                    local_offset = site - max(k for k in OFFSETS if k <= site)
                    expr_site = is_expressed_offset(local_offset)
                    for delta in (-1, 1):
                        counts["total_edits"] += 1
                        new_val = clip_allele(strands[side][site] + delta)
                        if new_val == strands[side][site]:
                            counts["clamped_edits"] += 1
                            counts["preserving_edits"] += 1
                            counts["neutral_edits"] += 1
                            continue
                        counts["changed_allele_edits"] += 1
                        mutated = [strands[0][:], strands[1][:]]
                        mutated[side][site] = new_val
                        after = evaluate_strands(mutated, EVIDENCE_SEQUENCES, EVIDENCE_GOAL)
                        old_sum = strands[0][site] + strands[1][site]
                        new_sum = mutated[0][site] + mutated[1][site]
                        expr_change = (
                            (new_sum != old_sum)
                            if (2 <= local_offset < 9)
                            else (expr_site and sign(new_sum) != sign(old_sum))
                        )
                        if expr_change:
                            counts["expressed_change_edits"] += 1
                        else:
                            counts["silent_change_edits"] += 1
                        if after["solves"]:
                            counts["preserving_edits"] += 1
                            counts["neutral_edits"] += 1
                        else:
                            counts["deleterious_edits"] += 1
                            if not after["switches"]:
                                counts["lost_switch_edits"] += 1
            total = counts["total_edits"]
            key = f"rows_{rows}_{label}"
            rows_summary[key] = dict(
                rows=rows,
                zygosity=label,
                total_edits=total,
                changed_allele_edits=counts["changed_allele_edits"],
                clamped_edits=counts["clamped_edits"],
                expressed_change_edits=counts["expressed_change_edits"],
                silent_change_edits=counts["silent_change_edits"],
                preserving_edits=counts["preserving_edits"],
                deleterious_edits=counts["deleterious_edits"],
                lost_switch_edits=counts["lost_switch_edits"],
                neutral_robustness=counts["preserving_edits"] / total,
                expressed_robustness=(
                    (counts["expressed_change_edits"] - counts["deleterious_edits"])
                    / counts["expressed_change_edits"]
                    if counts["expressed_change_edits"]
                    else 1.0
                ),
            )
    hom_check = evaluate_strands(_three_locus_strands(alleles, rows=1, copies=2), EVIDENCE_SEQUENCES, EVIDENCE_GOAL)
    require(not hom_check["solves"] and hom_check["switches"], "expected motor overdose failure on homozygote")
    return dict(
        by_width_and_zygosity=rows_summary,
        homozygote_motor_overdose=dict(
            alleles=[1, 1, 1],
            copies=2,
            summed_motor=2,
            offset_magnitude=192,
            anchor_half_width=112,
            winners=[list(r) for r in hom_check["winners"]],
            correct=hom_check["correct"],
            solves=hom_check["solves"],
            reason="summed diploid motor weight 2 produces ±192 offset exceeding ±112 anchor window",
        ),
    )


def _cross(a: list[int], b: list[int], cut: int) -> list[int]:
    return a[:cut] + b[cut:]


def analyze_inheritance_and_recombination() -> dict:
    """Exact Mendelian diploid segregation and single-point crossover loss on row 0."""
    width = OFFSETS[1]
    zero = [0] * width
    sol = [0] * width
    sol[0], sol[9], sol[7] = 1, 1, 1
    opp = [0] * width
    opp[0], opp[9], opp[7] = -1, 1, -1  # opposing polarity cancelling sol when paired
    sense_only = [0] * width
    sense_only[0] = 1
    loop_motor = [0] * width
    loop_motor[9], loop_motor[7] = 1, 1

    def mendelian(parent_a: tuple[list[int], list[int]], parent_b: tuple[list[int], list[int]]) -> dict:
        outcomes = Counter()
        for ga in parent_a:
            for gb in parent_b:
                res = evaluate_strands([ga, gb], EVIDENCE_SEQUENCES, EVIDENCE_GOAL)
                outcomes["total"] += 1
                outcomes["solves"] += int(res["solves"])
                outcomes["switches"] += int(res["switches"])
                outcomes["lost"] += int(not res["solves"])
                if not res["solves"] and (ga != zero or gb != zero):
                    outcomes["lost_with_nonzero_parent"] += 1
                if not res["solves"] and res["switches"]:
                    outcomes["lost_by_overdose"] += 1
        return dict(
            offspring_genotypes=outcomes["total"],
            solves=outcomes["solves"],
            lost=outcomes["lost"],
            lost_by_overdose=outcomes["lost_by_overdose"],
            retention_rate=outcomes["solves"] / outcomes["total"],
            loss_rate=outcomes["lost"] / outcomes["total"],
            overdose_loss_rate=outcomes["lost_by_overdose"] / outcomes["total"],
        )

    def crossover_cross(
        parent_a: tuple[list[int], list[int]],
        parent_b: tuple[list[int], list[int]],
    ) -> dict:
        # Enumerate all 4 strand pairings and all (width - 1) internal crossover cuts.
        cuts = range(1, width)
        outcomes = Counter()
        for ga0, ga1 in ((parent_a[0], parent_a[1]), (parent_a[1], parent_a[0])):
            for gb0, gb1 in ((parent_b[0], parent_b[1]), (parent_b[1], parent_b[0])):
                for cut in cuts:
                    gamete_a = _cross(ga0, ga1, cut)
                    gamete_b = _cross(gb0, gb1, cut)
                    res = evaluate_strands([gamete_a, gamete_b], EVIDENCE_SEQUENCES, EVIDENCE_GOAL)
                    outcomes["total"] += 1
                    outcomes["solves"] += int(res["solves"])
                    outcomes["lost"] += int(not res["solves"])
        return dict(
            cases=outcomes["total"],
            cuts=len(list(cuts)),
            solves=outcomes["solves"],
            lost=outcomes["lost"],
            retention_rate=outcomes["solves"] / outcomes["total"],
            loss_rate=outcomes["lost"] / outcomes["total"],
        )

    return dict(
        mendelian_segregation=dict(
            het_x_naive=mendelian((sol, zero), (zero, zero)),
            hom_x_naive_f1=mendelian((sol, sol), (zero, zero)),
            het_x_het=mendelian((sol, zero), (sol, zero)),
            opposing_het_x_het=mendelian((sol, zero), (opp, zero)),
        ),
        single_point_crossover_row0=dict(
            het_x_naive=crossover_cross((sol, zero), (zero, zero)),
            complementary_partials_x_partials=crossover_cross((sense_only, loop_motor), (zero, zero)),
            het_x_het=crossover_cross((sol, zero), (sol, zero)),
        ),
        locus_span_row0=dict(sense_site=0, gather_motor_site=7, self_loop_site=9, span_cuts=9),
    )


def analyze_mutation_opportunities(
    per_birth_rate: float = 0.125,  # matches controller.hpp !(draw.y & 7)
    per_expressed_locus_rate: float = 0.125 / 69.0,  # matched to 6-row expressed width
) -> dict:
    """Compare per-birth vs per-expressed-locus mutation opportunities across rows 1..6.

    Also includes an explicitly tagged ``diagnostic_only_state_table`` block
    showing opportunity dilution in 2-state and 4-state lookup tables from
    ``controller.hpp`` (12*n active entries). Those tables are NEVER part of
    the evolving <=6-row brain.
    """
    require(0.0 < per_birth_rate <= 1.0, "per_birth_rate must be in (0, 1]")
    require(0.0 < per_expressed_locus_rate <= 1.0, "per_expressed_locus_rate must be in (0, 1]")
    minimal_loci = 3
    by_rows = []
    for rows in range(1, MAX_ROWS + 1):
        expr_loci = expressed_locus_count(rows)
        tot_loci = total_locus_count(rows)
        # Diploid: 2 strands.
        diploid_expr = 2 * expr_loci
        diploid_tot = 2 * tot_loci
        # Fixed per-birth rate: one mutation event distributed over expressed loci (or total).
        p_hit_3_per_birth_expr = per_birth_rate * (minimal_loci / expr_loci)
        p_hit_3_per_birth_diploid = per_birth_rate * (minimal_loci / diploid_tot)
        # Fixed per-expressed-locus rate: each expressed locus mutates independently.
        p_hit_3_per_locus = 1.0 - (1.0 - per_expressed_locus_rate) ** minimal_loci
        p_any_background_per_locus = 1.0 - (1.0 - per_expressed_locus_rate) ** max(0, expr_loci - minimal_loci)
        expected_mutations_per_birth = per_expressed_locus_rate * expr_loci
        by_rows.append(dict(
            rows=rows,
            expressed_loci_per_strand=expr_loci,
            total_loci_per_strand=tot_loci,
            diploid_expressed_loci=diploid_expr,
            diploid_total_loci=diploid_tot,
            per_birth_hit_3locus_expressed=p_hit_3_per_birth_expr,
            per_birth_hit_3locus_diploid_total=p_hit_3_per_birth_diploid,
            per_expressed_locus_hit_3locus=p_hit_3_per_locus,
            per_expressed_locus_background_load=p_any_background_per_locus,
            per_expressed_locus_expected_mutations=expected_mutations_per_birth,
            expected_births_to_hit_3_per_birth_expr=1.0 / p_hit_3_per_birth_expr,
            expected_births_to_hit_3_per_locus=1.0 / p_hit_3_per_locus,
            # Exact binomial probability of >=1 hit on the 3-locus target in 256 births.
            p_hit_in_256_births_per_birth=1.0 - (1.0 - p_hit_3_per_birth_expr) ** 256,
            p_hit_in_256_births_per_locus=1.0 - (1.0 - p_hit_3_per_locus) ** 256,
        ))
    # Explicit diagnostic-only comparison against 2-state and 4-state lookup tables.
    diag_tables = []
    for states in (2, 4):
        active_entries = 12 * states  # exact controller.hpp active loci: 9*n + 3*n
        p_hit_1_per_birth = per_birth_rate * (1.0 / active_entries)
        p_hit_3_per_birth = per_birth_rate * (min(3, active_entries) / active_entries)
        diag_tables.append(dict(
            diagnostic_only=True,
            inside_evolving_population=False,
            states=states,
            table_bytes=96,
            active_entries=active_entries,
            per_birth_hit_1entry=p_hit_1_per_birth,
            per_birth_hit_3entries=p_hit_3_per_birth,
            expected_births_to_hit_3_per_birth=1.0 / p_hit_3_per_birth,
        ))
    return dict(
        per_birth_rate=per_birth_rate,
        per_expressed_locus_rate=per_expressed_locus_rate,
        minimal_target_loci=minimal_loci,
        by_rows=by_rows,
        diagnostic_only_state_table=dict(
            diagnostic_only=True,
            inside_evolving_population=False,
            note="2-state and 4-state table comparisons are diagnostic only and never enter <=6-row evolving populations.",
            tables=diag_tables,
        ),
    )


def build(samples_per_width: int = 256, seed: int = 20261229) -> dict:
    """Run the complete <=6-row evolutionary accessibility audit."""
    landscape = analyze_three_locus_landscape()
    initial = analyze_random_initial_mechanisms(samples_per_width=samples_per_width, seed=seed)
    robustness = analyze_mutational_robustness()
    inheritance = analyze_inheritance_and_recombination()
    opportunities = analyze_mutation_opportunities()
    # Verify exact known-positive and constraint checks.
    pos = evaluate_strands(_three_locus_strands((1, 1, 1), rows=1, copies=1))
    require(pos["rows"] <= MAX_ROWS and pos["solves"] and pos["retains_distinct_sign"], "known positive failed")
    body = dict(
        schema=SCHEMA,
        max_rows=MAX_ROWS,
        zero_hidden_layers=True,
        zero_external_tables=True,
        execution_authority=False,
        landscape=landscape,
        initial_mechanisms=initial,
        mutational_robustness=robustness,
        inheritance_and_recombination=inheritance,
        mutation_opportunities=opportunities,
    )
    body["sha256"] = digest(body)
    return body


if __name__ == "__main__":
    import json

    print(json.dumps(build(), indent=2, sort_keys=True))
