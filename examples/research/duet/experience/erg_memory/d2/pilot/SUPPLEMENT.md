# The fresh-sign duration gain extends beyond the pilot

29 December 2026 · [Supplemental prediction](PLAN.md) ·
[Checked panel](data/pilot_fresh_lag.json) · [Calculation](supplement.json) ·
[Earlier bounds](README.md) · [Main study](../README.md)

**At least 2,948 additional ticks accrued in aggregate among the 144
fresh-sign population pairs dying in both challenge branches outside
the first 38 pilots, within the first 792 positions.** The prediction
passed. One or more of these populations must have lasted longer with
the original reading order. Neither the number nor identity of all
beneficiaries is known.

The original six-arm intersection took 2,730,735 logical world ticks.
Changing only the last arm to substitute the second most recent balance
for the third gave 2,721,148. The five common arms and the last arm's
development cancel. Exactly seven of the 38 pilots entered the
fresh-sign challenge. Both branches died in all seven cases. Thus
the net advantage on those seven is exactly **9,587 ticks**.

| Fresh signs | First 38 | Next 754 | First 792 |
|---|---:|---:|---:|
| Challenge entrants | 7 | 152 | 159 |
| Survived ordinary only | 0 | 8 | 8 |
| Failed both challenges | 7 | 144 | 151 |
| Ordinary minus substitution ticks | 9,587 | 118,140 | 127,727 |
| Maximum from one-sided survival | 0 | 115,192 | 115,192 |
| Minimum from paired failures | 9,587 | 2,948 | 12,535 |

Eight one-sided survivors account for at most 8 × 14,399 ticks.
The lower bound subtracts that maximum. It makes no assumption
about physical reuse or which failed population benefited. The
positive bound pertains to a specific subgroup. It leaves all four
main quarter bounds unchanged.

This extra ERG panel had 228 assignments and 1,476,757 physical
ticks. Its five repeated arms are controls. It adds no new origins.
The [reader](study.py) checks all old and new margins, pilot pair
entries, the complete main study and the two duration sums.
Run `python3 -BS -m examples.research.duet.experience.erg_memory.d2.pilot.study`.
Optional `--exports` checks the single original private export.
