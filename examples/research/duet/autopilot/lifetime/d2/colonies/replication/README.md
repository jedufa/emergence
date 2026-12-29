# Mutation increased passing draws under random interruptions

29 December 2026 · [Plan](PLAN.md) · [All 3,584 outcomes](pools.csv) ·
[Recount and intervals](results.json) · [Original protocol](../PLAN.md)

**With random interruptions, 137 of 512 assigned pools produced a
passing endpoint draw with mutation, versus 62 without it.** Overall
occupancy differed by only two pools. The second directional prediction
failed. Mutating populations without interruptions produced 143 passing
draws. The study does not show that interruptions increased the
per-start chance of finding a passing table.

This is a new random-seed replication in a deliberately small digital
ecology. The population experiences costs, variable food payoffs, death,
reproduction and competition for space. The imposed memory test has
no role in selection. It supplies feedback in detached copies and
requires all 16 answers. Those answers alone cannot establish voluntary
learning. This is a separate instrument from W32 and D4.

## Every pool counts

Each row starts with the same 512 independently generated pools of
256 cells. Across arms there were 1,606,696,883 cell decisions. A
single endpoint draw chosen uniformly among survivors represents each
occupied pool. The interval is a marginal 95% Wilson interval for the
pass rate per start. The last column uses only the 111 matched pools
whose founders all failed the imposed test.

| Food, inheritance | Extinct | Occupied miss | Pass | Rate and interval | Pass from 111 |
|---|---:|---:|---:|---:|---:|
| Uninterrupted, fixed | 0 | 406 | 106 | 20.7% (17.4–24.4) | 0 |
| Uninterrupted, mutation | 0 | 369 | 143 | 27.9% (24.2–31.9) | 37 |
| Random, fixed | 364 | 86 | 62 | 12.1% (9.6–15.2) | 0 |
| Random, mutation | 362 | 13 | 137 | 26.8% (23.1–30.8) | 20 |
| Isolated, mutation | 422 | 11 | 79 | 15.4% (12.6–18.8) | 3 |
| Triples, mutation | 409 | 13 | 90 | 17.6% (14.5–21.1) | 10 |
| Mixed, mutation | 404 | 8 | 100 | 19.5% (16.3–23.2) | 17 |

The third prediction held. In the 111 initially negative pools,
random interruptions with mutation left 22 occupied and produced
20 passing draws. Their first passing edits along the sampled
ancestries reached 19 distinct tables. Among all 137 passing draws
in this arm, 80 descended from a nonpassing founder and 14 had
lost the property at least once along the sampled line. These groups
can overlap. The architecture permits many answers in advance.
An exhaustive check found 800 passing legal genotypes among 147,456.
This is acquisition of an inherited capacity in the digital ecology.
Each newborn's private state starts at zero.

## Matched comparisons

Wins mean only the first arm passed, losses only the second.
Differences and simultaneous conservative 95% intervals are in
percentage points per assigned pool. The last column is a two-sided
exact sign probability adjusted for all four comparisons.

| First versus second | Wins | Losses | Both | Neither | Difference and interval | Adjusted p |
|---|---:|---:|---:|---:|---:|---:|
| Random mutation versus random fixed | 87 | 12 | 50 | 363 | +14.65 (+7.90 to +21.05) | 1.35 × 10⁻¹⁴ |
| Random versus uninterrupted, mutation | 105 | 111 | 32 | 264 | −1.17 (−11.18 to +8.86) | 1 |
| Triples versus isolated | 43 | 32 | 47 | 390 | +2.15 (−4.36 to +8.60) | 0.992 |
| Mixed versus triples | 51 | 41 | 49 | 371 | +1.95 (−5.16 to +9.02) | 1 |

The intervals bound each discordant probability with equal-tailed
Clopper–Pearson limits at error 0.05/8 and subtract opposite ends.
A union bound covers all four differences under independent pool
sampling. Related cells and individual offers are never treated
as replicates. The pilot contributes no observations.

## Matching food opportunity

All three periodic arms offer 40 food and 24 blank ticks per 64.
Triples and mixed also share eight five-offer runs. Their blank runs
last either three each or alternately one and five. Each new cell
starts at a random food position. The realized blank shares were
37.128%, 37.157% and 37.158% for isolated, triples and mixed.
These totals reflect survival and replacement. The number of
actual decisions differs by arm. The two predicted increases are
both small relative to uncertainty. An effect of clustering remains
unresolved. Periodicity, mean exposure, initial phase and stream
consumption also differ from the original random interruptions.

## Reproduction

Run from the repository root with Python 3.10 or later and g++.
The generated files and build products stay outside the source tree.
The first build uses the original four-condition function unchanged
and a separate gap-countdown copy for the periodic conditions. The
second uses the original program with only the ID range changed for
the first four arms and explicit tick strings for periodic food.
Both use the same underlying simulation logic. Both builds agreed on
all 3,584 output records including lineages and exposure counters.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.replication
d=examples/research/duet/autopilot/lifetime/d2/colonies/replication
work=$(mktemp -d)
nice -n 5 python3 -BS -m "$m.generate" --jobs 4 "$work/pools.csv"
cmp "$work/pools.csv" "$d/pools.csv"
nice -n 5 python3 -BS -m "$m.crosscheck"
python3 -BS -m "$m.report" "$work/pools.csv"
python3 -BS -m unittest "$m.test_replication"
```

Gap codes 0 through 4 mean uninterrupted, random, isolated, triples
and mixed respectively. Fixed inheritance has mutate equal to zero.
Absent endpoint fields use −1. The source hash binds both drivers
to the original ecology. The generated digest in results.json
identifies this complete panel.
