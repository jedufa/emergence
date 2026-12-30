#!/usr/bin/env python3
"""Claim 1 reproduction: PRNG bit-reuse in full_evolution_workhorse_v2.cu.

Verifies:
1. Exact distribution over all 65,536 low-16-bit values of mutation_draw for
   default_rate (8192), adjacent thresholds (8191, 8193), and small thresholds
   (< 32), matching full_evolution_workhorse_v2.cu lines 1253-1267 verbatim.
2. Empirical verification via an exact Python implementation of Philox4x32-10
   addressed_rng (lines 195-282) over 200,000 child IDs.
3. Confirms which phenotypically active expressed loci (0, 3, 31) are frozen at
   default rate 8192.
4. Checks workhorse mutation_law / movement_law / ordinary_birth_law in
   workhorse/contract.py and semantic_evidence.py to separate bugs from
   intentional workhorse contract choices.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

MASK32 = 0xFFFFFFFF
K_GENOME_LOCI = 32
K_DEFAULT_THRESHOLD = 8192
K_RNG_EPOCH = 4
K_DOMAIN_MUTATION = 0x43


def rotl32(value: int, shift: int) -> int:
    value &= MASK32
    return ((value << shift) | (value >> (32 - shift))) & MASK32


def rng_tick_key(rng_key: int, world_uid: int, absolute_tick: int) -> tuple[int, int]:
    key_low = rng_key & MASK32
    key_high = (rng_key >> 32) & MASK32
    uid_low = world_uid & MASK32
    uid_high = (world_uid >> 32) & MASK32
    tick_low = absolute_tick & MASK32
    tick_high = (absolute_tick >> 32) & MASK32
    first = (
        key_low
        ^ rotl32(key_high, 7)
        ^ rotl32(uid_low, 13)
        ^ rotl32(uid_high, 23)
        ^ rotl32(tick_low, 3)
        ^ rotl32(tick_high, 17)
        ^ 0x9E3779B9
        ^ (K_RNG_EPOCH & MASK32)
    ) & MASK32
    second = (
        key_high
        ^ rotl32(key_low, 11)
        ^ rotl32(uid_high, 5)
        ^ rotl32(uid_low, 19)
        ^ rotl32(tick_high, 29)
        ^ rotl32(tick_low, 9)
        ^ 0xBB67AE85
    ) & MASK32
    first = (first + rotl32(second, 15)) & MASK32
    second = (second ^ rotl32(first, 21)) & MASK32
    first = (first + rotl32(second, 9)) & MASK32
    return first, second


def rng_address_counter(
    domain: int, subject: int, operation: int, draw: int
) -> tuple[int, int, int, int]:
    domain_low, domain_high = domain & MASK32, (domain >> 32) & MASK32
    subject_low, subject_high = subject & MASK32, (subject >> 32) & MASK32
    operation_low, operation_high = operation & MASK32, (operation >> 32) & MASK32
    draw_low, draw_high = draw & MASK32, (draw >> 32) & MASK32
    return (
        (subject_low ^ rotl32(domain_high, 5) ^ rotl32(operation_low, 17) ^ rotl32(draw_high, 27)) & MASK32,
        (subject_high ^ rotl32(domain_low, 7) ^ rotl32(operation_high, 19) ^ rotl32(draw_low, 29)) & MASK32,
        (domain_low ^ rotl32(subject_high, 11) ^ rotl32(operation_low, 23) ^ rotl32(draw_high, 3)) & MASK32,
        (domain_high ^ rotl32(subject_low, 13) ^ rotl32(operation_high, 25) ^ rotl32(draw_low, 5)) & MASK32,
    )


def philox4x32_10(
    counter: tuple[int, int, int, int], key: tuple[int, int]
) -> tuple[int, int, int, int]:
    cx, cy, cz, cw = counter
    kx, ky = key
    mul0, mul1 = 0xD2511F53, 0xCD9E8D57
    weyl0, weyl1 = 0x9E3779B9, 0xBB67AE85
    for _ in range(10):
        p0 = mul0 * cx
        p1 = mul1 * cz
        low0, high0 = p0 & MASK32, (p0 >> 32) & MASK32
        low1, high1 = p1 & MASK32, (p1 >> 32) & MASK32
        cx = (high1 ^ cy ^ kx) & MASK32
        cy = low1
        cz = (high0 ^ cw ^ ky) & MASK32
        cw = low0
        kx = (kx + weyl0) & MASK32
        ky = (ky + weyl1) & MASK32
    return cx, cy, cz, cw


def addressed_rng(
    rng_key: int, world_uid: int, tick: int, domain: int, subject: int
) -> int:
    return philox4x32_10(
        rng_address_counter(domain, subject, 0, 0),
        rng_tick_key(rng_key, world_uid, tick),
    )[0]


def select_locus(mutation_draw: int, threshold: int) -> int:
    default_rate = threshold == K_DEFAULT_THRESHOLD
    selected = (
        (mutation_draw & 7) == 0
        if default_rate
        else (mutation_draw & 0xFFFF) < threshold
    )
    return mutation_draw % K_GENOME_LOCI if selected else -1


def exact_distribution(threshold: int) -> dict[str, object]:
    counts = [0] * K_GENOME_LOCI
    total_selected = 0
    for low16 in range(65536):
        locus = select_locus(low16, threshold)
        if locus >= 0:
            counts[locus] += 1
            total_selected += 1
    active_loci = [i for i, c in enumerate(counts) if c > 0]
    frozen_loci = [i for i, c in enumerate(counts) if c == 0]
    return {
        "threshold": threshold,
        "selected_count_of_65536": total_selected,
        "selected_probability": total_selected / 65536.0,
        "active_locus_count": len(active_loci),
        "frozen_locus_count": len(frozen_loci),
        "frozen_fraction": len(frozen_loci) / K_GENOME_LOCI,
        "active_loci": active_loci,
        "locus_0_prob": counts[0] / 65536.0,
        "locus_3_prob": counts[3] / 65536.0,
        "locus_8_prob": counts[8] / 65536.0,
        "locus_31_prob": counts[31] / 65536.0,
        "locus_counts": counts,
    }


def main() -> None:
    thresholds = [8191, 8192, 8193, 1, 8, 16, 31, 32, 65536]
    exact = {str(t): exact_distribution(t) for t in thresholds}

    p0_8192 = exact["8192"]["locus_0_prob"]
    p0_8191 = exact["8191"]["locus_0_prob"]
    p0_8193 = exact["8193"]["locus_0_prob"]
    assert exact["8192"]["active_loci"] == [0, 8, 16, 24]
    assert exact["8192"]["frozen_locus_count"] == 28
    assert exact["8192"]["frozen_fraction"] == 0.875
    assert exact["8192"]["locus_3_prob"] == 0.0
    assert exact["8192"]["locus_31_prob"] == 0.0
    assert exact["8191"]["active_locus_count"] == 32
    assert exact["8193"]["active_locus_count"] == 32
    assert exact["8"]["active_loci"] == [0, 1, 2, 3, 4, 5, 6, 7]

    # Empirical Philox4x32-10 sample matching workhorse addressed_rng.
    n_samples = 200_000
    emp_counts = {str(t): [0] * K_GENOME_LOCI for t in (8191, 8192, 8193)}
    for child_id in range(1, n_samples + 1):
        draw = addressed_rng(rng_key=12345, world_uid=1, tick=10, domain=K_DOMAIN_MUTATION, subject=child_id)
        for t in (8191, 8192, 8193):
            locus = select_locus(draw, t)
            if locus >= 0:
                emp_counts[str(t)][locus] += 1

    from engine.perf.cuda_full_evolution_v2.workhorse.contract import _TRANSITION_SEMANTICS_V2

    summary = {
        "exact_8191": {k: v for k, v in exact["8191"].items() if k != "locus_counts"},
        "exact_8192": {k: v for k, v in exact["8192"].items() if k != "locus_counts"},
        "exact_8193": {k: v for k, v in exact["8193"].items() if k != "locus_counts"},
        "locus_0_ratio_8192_over_8191": p0_8192 / p0_8191,
        "locus_0_ratio_8192_over_8193": p0_8192 / p0_8193,
        "non_default_bias_8191_locus0_vs_locus31": (
            exact["8191"]["locus_counts"][0],
            exact["8191"]["locus_counts"][31],
        ),
        "non_default_bias_8193_locus0_vs_locus1": (
            exact["8193"]["locus_counts"][0],
            exact["8193"]["locus_counts"][1],
        ),
        "small_threshold_active_loci": {
            str(t): exact[str(t)]["active_loci"] for t in (1, 8, 16, 31, 32)
        },
        "empirical_philox_200k": {
            t: {
                "selected": sum(c),
                "active_loci": [i for i, x in enumerate(c) if x > 0],
                "locus_0": c[0],
                "locus_1": c[1],
                "locus_3": c[3],
                "locus_8": c[8],
                "locus_31": c[31],
            }
            for t, c in emp_counts.items()
        },
        "workhorse_contract_mutation_law": _TRANSITION_SEMANTICS_V2["mutation_law"],
        "workhorse_contract_policy_and_observation": _TRANSITION_SEMANTICS_V2["policy_and_observation"],
        "workhorse_contract_ordinary_birth_law": _TRANSITION_SEMANTICS_V2["ordinary_birth_law"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
