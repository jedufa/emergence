# Ordered development produced more joint survivors on this panel

The [prediction](../../transfer288.md) favored permuted over ordered
development. At tick 72,000, 46 permuted and 54 ordered populations
persisted at **both** challenge speeds. Permuted won 5 matched pairs,
lost 13 and tied 494, a difference of **−1.5625 percentage points**
across all 512 starts. The prespecified two-sided exact sign test on
18 discordant pairs gave **p = 0.09625**. The direction again opposed
the prediction. The evidence leaves the size and direction of a
repeatable effect uncertain.

The earlier [384 study](../pressure/README.md) had zero permuted and
two ordered joint successes. The [calibration](../../gradient.md) on
those first four blocks selected 288 because 40 of 85 fixed-history
entrants persisted at eight ticks per rank. This follow-up uses b05–b08,
the same starts as the calibration check. Both the pressure and the
founders differ from the earlier study, so the two comparisons stay
separate.

## What persisted

Of the 512 rotating scattered starts, 101 reached tick 2,400 and 85
reached 4,800. Those same 85 reached the fork at 8,448. All 427 earlier
losses remain in the comparison. One additional ordered population
died before the final two neutral cycles. The other histories kept all
85 to challenge entry at tick 57,600.

One intact copy continued on the original field at eight ticks per
rank. Another switched to sixteen, a rate withheld during development.
At 69,888 both speeds had presented each rank for 48 ticks per site.
The final 2,112 ticks differed in scheduled exposure.

| History | Entrants | Joint at 69,888 | Final at 8 | Final at 16 | Joint at 72,000 | Joint per entrant |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 85 | 42 | 41 | 56 | 41/512 | 48.2% |
| Ordered | 84 | 56 | 57 | 63 | 54/512 | 64.3% |
| Permuted | 85 | 46 | 49 | 61 | 46/512 | 54.1% |

At the exposure-balanced checkpoint the permuted history won 5 and
lost 15 joint comparisons against ordered. At the final checkpoint
ordered beat fixed in 16 pairs and lost 3 (+2.539 points). Permuted
beat fixed in 12 and lost 7 (+0.977 points). These comparisons are
descriptive. The last column conditions on successful challenge entry.

Across the 84 starts that entered all histories, 34 persisted at both
speeds under all three histories and 62 did so under at least one.
At the final checkpoint no member of any entry population remained.
Reproduction and spatial selection continued while mutation was
frozen. These outcomes show population persistence across speeds on
the same field. They cannot establish individual adaptation, inherited
generality or transfer to a new field.

## Effects of limiting private readout

Latest-only copies rebuilt private scores from the newest observation.
Scores changed at least once in 506 of 508 matched challenge pairs.
A score change can leave the action unchanged. Losses count intact
successes lost under latest-only. Rescues count the opposite direction.

| History | Losses / rescues at 8 | Losses / rescues at 16 | Joint losses / rescues | Joint latest-only survivors |
| --- | ---: | ---: | ---: | ---: |
| Fixed | 3 / 9 | 5 / 5 | 3 / 7 | 45 |
| Ordered | 9 / 3 | 6 / 5 | 7 / 3 | 50 |
| Permuted | 8 / 9 | 11 / 3 | 6 / 7 | 47 |

The fixed sixteen-tick comparison illustrates the problem with a net
change alone. Both copies produced 56 survivors, with ten matched
starts switching outcome. This broad intervention does not identify
which private circuit or which individual caused the change.

## Physical exposure and turnover

Ordered and permuted development scheduled eleven whole cycles each
at 96 and 192 followed by two at 144. Their planned hazardous time
matched at every site. Fixed at 144 matched the mean threshold. On
only 36 of the 512 fields did it also match cumulative hazardous time.
The table covers the 85 settled starts from fork to entry, including
the ordered extinction. Each history scheduled 4,278,190,080 site-ticks.
Actual exposure counts decisions on hazardous sites before acting.
Signed food subtracts harmful consumption from intake before other
costs. Carrier counts give populations with at least one matching
directional subtraction at entry.

| History | Planned hazardous site-ticks | Hazardous decisions / all decisions | Signed food | Births | Narrow / wide |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 538,902,528 | 268,003,871 / 2,136,640,805 (12.543%) | 1,567,650,175 | 12,787,105 | 11 / 11 |
| Ordered | 546,471,936 | 265,200,118 / 2,107,201,302 (12.585%) | 1,554,449,141 | 12,687,088 | 11 / 18 |
| Permuted | 546,471,936 | 265,724,151 / 2,107,832,260 (12.607%) | 1,563,283,941 | 12,649,861 | 13 / 14 |

## Reproduce the checks

The [CPU driver](https://github.com/jedufa/emergence/blob/61cfbc2150de685aaabddc4fdb875f89ab975c02/examples/research/duet/d4/transfer288.py)
changed one challenge argument in a disposable copy of the original
program. Replacing that file's digest with the original in the build
manifest recovered the 384 study's source digest. The [settlement
table](settlement.csv) keeps the native 384 site count for comparison
and adds the independently reconstructed 288 count.

All 512 [fixed development](development.csv) prefixes, entry states
and private-history hashes matched their expansion references. Subtracting
the separately replayed 384 challenge counts from original totals
verified all common development counters. All 170 exposed fixed
eight-tick challenge copies matched the independent [288 check](../gradient/check/copies.csv)
on every common counter, final frame hash and private-history hash.
The [challenge table](challenges.csv) retains 1,016 observations and
5,128 no-entry rows. The [audit](audit.json) counts shared execution
once in its 23,988,778 physical ticks.

Run the [archive test](../../test_transfer288.py) from the repository
root to verify the [receipt](receipt.json), reconstruct both expansion
groups, repeat the calibration and control checks, and recompute the
paired analysis without launching any worlds.

```sh
python3 -BS -m unittest examples.research.duet.d4.test_transfer288
```
