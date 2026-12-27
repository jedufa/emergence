# A third reading mattered more when recent balances agreed

In **18 of 19 independently evolved populations**, replacing the
third balance changed a larger fraction of choices when the two
latest balances were equal, comparing decisions matched for age,
wealth, site and potential signed harvest. The earlier fourth-reading
effect did not clearly recur on these intact histories.

This is a completed **decision study**. The predeclared survival
comparisons were interrupted. Their [predictions](measurement/forecast.csv)
stay sealed as originally published. No test-field outcome is used here.

## What was measured

We selected 19 ordinary survivors at 72,000 from two panels with
random initial policies, excluding the origin of the earlier
[fourth-reading finding](../filters/inheritance/outputs/older/ties/README.md).
Their real histories had been unrestricted. We continued each for
3,600 steps on one fresh food field with mutation disabled. They made
34,196,213 choices. We sampled 6,839,165 and checked both parental
transmissions on 210,919 births. These are repeated observations from
19 origins, with substantial selection for prior survival.

A, B, C, D and E are the newest through fifth-newest personal energy
balances. In a private calculation at the same decision we supplied
B for C, or separately E for D. We checked the action against the
choice with the real input. For each match between A=B and A≠B
decisions the [observer](gate.hpp) used the first available example of
each type within the same origin and stratum. The two examples need
not involve the same individual or time. The private calculations
never changed the population.

| Private change | Matched pairs | Choice changed on A=B | Choice changed on A≠B | Origin wins / losses / ties |
| --- | ---: | ---: | ---: | ---: |
| C→B | 3,116 | 628 (20.15%) | 291 (9.34%) | 18 / 1 / 0 |
| D→E | 2,198 | 15 (0.68%) | 13 (0.59%) | 4 / 2 / 13 |

In 543 pairs only the A=B choice changed after C→B. In 206 only
the A≠B choice changed. Both changed in 85, neither in 2,282.
Omitting any one origin left a pooled difference of 10.13 to 11.55
percentage points. Origin 3955238573 went the other way.
The matched origin sign test gives adjusted p = 0.00061035.
This is **exploratory**. Matching was planned, but the family of
eight sign tests was defined after looking at measurements.

The pooled counts tell only part of the story. Across eligible probes,
C actually differed from B *less* often on ties, 21.37% versus 28.42%.
Where the substitution changed the value, it changed the decision in
67.96% versus 38.77%. This conditional difference had the same sign
in all 19 origins. Counting all eligible probes without matching or
conditioning gave only 14 versus five origin wins (adjusted p = 0.509).
Tie decisions were more numerous. For D→E even the total number of
changes was higher on ties in 16 origins, while the matched difference
was small. Raw counts alone are insufficient.

## A possible explanation in the wiring

Classify each source at 72,000 by which of three previously studied
output formulas occurs in more than half the agents. Fourteen were
dominated by C−B, four by A−2B+C and one by C−A. The latter five
were exactly the five highest ratios of tied to unequal choice-change
rates after C→B. The [origin table](wiring.csv) includes a near miss
on the forecast rule, 3958274986 at 1.986 against the threshold of two.

When A=B, all three expressions reduce to C−B. Replacing C with B
then gives zero. When A differs from B, the last two expressions
retain A−B or B−A. On probes where the substitute actually differed,
the score vector changed as follows.

| Dominant formula | Origins | A=B | A≠B |
| --- | ---: | ---: | ---: |
| C−B | 14 | 99.74% | 99.33% |
| A−2B+C or C−A | 5 | 99.70% | 42.55% |

This grouping is post hoc. Coefficients describe unclipped wiring.
Other outputs, clipping, the motor weights and which agents survive
can all matter. This does not establish a programmed switch. The
[matched intervention plan](matched/PLAN.md) asks whether equalizing
the number and direction of changed actions preserves a survival effect.

## Evidence and replay

* [Design](PLAN.md), [windows](measurement/windows.csv),
  [frame hashes](measurement/frames.csv), [profiles](measurement/profiles.csv)
  and [sealed forecasts](measurement/forecast.csv).
* [Measurement driver](run.py), [forecast builder](forecast.py) and
  [survival verifier](verify.py). The latter needs the unfinished runs.
* [Decision analysis](explore.mjs) and [full counts and tests](decisions.json).
  The eight exploratory comparisons cross the two substitutions with
  changes per eligible probe, per different input, within matched pairs
  and total changes. Two-sided sign tests drop ties and multiply p by eight.

From the repository root run
`node examples/research/duet/experience/natural_ties/explore.mjs`.
The analysis checks the four measurement digests, counts, flags,
and both summaries. The analysis functions ran on the public data
in JavaScript. The Node filesystem wrapper was not exercised during
the outage. See the [interruption record](../INTERRUPTION.md) before
resuming the survival work.
