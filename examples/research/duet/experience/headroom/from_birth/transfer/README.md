# Cheaper storage favored deeper circuits. The behavior forecast still worked.

**Halving the price of storage increased the fraction of agents with a
path at least seven positions deep.** Across the 64 matched worlds,
that fraction rose from 4.89% to 14.25% on average. Fewer than one
world in eight survived the challenge at either price in this paired
sample. The survival difference missed its planned threshold.

Across all 256 cheaper histories, the [earlier forecast](../forecast/README.md)
identified **40 of the 42 survivors**.
Two survivors escaped detection. The earlier study had no such misses.

## What we changed

These are prepared foragers on the [designed seven-step task](../../PLAN.md)
with a visible clock, a supplied site sign and an operation that can
move an existing output to a new memory position. A negative sign
seven ticks earlier at the same site allows spoilage. Both extra strands
start empty. Agents pay from their first decision. We changed a single
parameter. At every step the chance of losing one energy unit fell
from expressed width / 128 to expressed width / 256. At equal width,
identity and time each lower-price debit is also a standard-price debit.

All 256 cheaper histories and all 64 matched standard histories reached
the risk increase at 57,600. Every fourth key got both treatments.
We kept mutation and selection throughout. Survival requires a living
population at 72,000. The [plan](PLAN.md) froze the sample, thresholds,
six comparisons and correction. The [full forecast](https://github.com/jedufa/emergence/commit/2f0c80133196ad45e07b52e8ea332fa27b0a4502)
was public before we examined challenge results. It matches all five
[development checkpoints](checkpoints) byte for byte.

## How much more memory did evolution retain?

| At the same 64 starting keys | Standard | Half price |
|---|---:|---:|
| Mean expressed width at the risk increase | 2.09 | 3.93 |
| Mean fraction with depth ≥7 then | 4.89% | 14.25% |
| Cumulative width over all mild decisions | 2,853,844,789 | 4,423,638,739 |
| Actual energy charged in development | 22,287,288 | 17,282,899 |
| Intact survivors at the endpoint | 4 | 7 |

The [descriptive totals](descriptive/charges.csv) show why halving
the unit price saved only 22.5% of the energy charged. Total expressed
width across decisions grew by 55%. Each population has equal weight
in the two switch means. Totals sum across decisions.

The depth fraction was higher under the cheaper price in 36 pairs,
lower in nine and tied in 19. The mean paired increase was 9.36
percentage points. The exact two-sided sign test gave adjusted
p = 0.000394. For survival, six pairs favored the cheaper price,
three favored standard and 55 tied, adjusted p = 1. The 42 survivors
among the full 256 cannot be compared directly with four among
the matched 64 to infer a price effect.

## Forecast errors and calibration

The behavior flag required gathering at least 1.5 percentage points
more often when sign seven was set positive than when set negative
in the same decisions. The last three mild windows supplied
47,614,658 eligible paired probes, including movers. The alternative
flag required a path of depth ≥7 in at least one third of the living
population. Both rules came from earlier work. Neither was refitted.

Specific success requires intact survival, survival in separate
challenges replacing signs six and eight, and extinction with sign
seven replaced. Each substitution uses a separately keyed fair sign
only when scoring. Real history keeps updating.

| Outcome at half price | Rule | Flagged | Hits | False alarms | Misses |
|---|---|---:|---:|---:|---:|
| Intact | Behavior | 45 | 40 | 5 | 2 |
| Intact | Depth | 49 | 41 | 8 | 1 |
| Specific | Behavior | 45 | 32 | 13 | 0 |
| Specific | Depth | 49 | 32 | 17 | 0 |

Both [enrichment tests](data/enrichment.csv) passed for behavior,
with adjusted p = 5.75 × 10⁻³⁸ for intact and 7.52 × 10⁻³⁰ for
specific success. The two outcomes overlap. Every behavior flag was
also a depth flag. Only four histories separated the rules. Behavior
won three of those four on intact classification and all four on
specific classification. Neither [paired accuracy test](data/paired.csv)
passed, adjusted p = 1 and 0.75. Both rules correctly identified all
four intact standard-price survivors and gave no intact false alarms
on the smaller reference sample.

The [two intact misses](data/cases.csv) were 3922332105 and 3925039636,
with responses of 1.233 and 0.963 percentage points. Neither survived
either neighboring replacement. Depth caught the second. The earlier
behavior flag implied an 82.4% survival probability when positive and
0% when negative. The new [observed rates](data/calibration.csv)
were 88.9% and 0.95%. Its [mean squared probability error](data/scores.csv)
was 0.0259 compared with 0.0302 for depth and 0.1491 for assigning
the earlier overall survival rate to everyone. These comparisons
are descriptive.

Of the 42 intact survivors, 35 survived sign six replacement and
36 survived sign eight replacement. All 42 died 616 to 1,465 ticks
after sign seven replacement began. [All three substitutions](descriptive/replacements.csv)
changed scores in all 42 histories. Only 32 survived both neighbors.
Across all 256 cheaper histories, including intact failures,
39 survived each neighboring replacement and zero survived seventh
replacement. An altered score need not imply an altered action.

## Checks and boundaries

One key, 3920000071, also appeared in an [earlier fertility schedule](OVERLAP_PLAN.md).
We detected the overlap after simulations began and before examining
outcomes. We kept it in all primary tests. Excluding only that key
gave 40 of 42 intact hits and 32 of 32 specific hits on 255 starts.
The depth advantage was 35 wins to nine losses across 63 pairs.
[All six decisions](sensitivity) stayed the same.

The [run history](LOG.md) covers a lost executor, exact-key restart,
recovery checkpoints and the overlap disclosure. The [reproduction
guide](REPLAY.md) includes the raw windows, all errors, alternate
compiler checks and an independent recomputation. Eight technical
replays matched exactly. The task tests evolutionary use of a
supplied signal. The results leave individual learning and the
origin of the signal untested.

## When did the price matter?

The [same 64 starts at all four price combinations](switch/README.md)
separate the two time periods. All four survivors after standard
development survived at either challenge price. Of seven survivors
with cheaper storage throughout, five also survived a return to the
standard price at the switch. All eight planned timing comparisons
missed their thresholds.
