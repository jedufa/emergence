# Does a behavioral forecast travel when storage costs half as much?

Prospective CPU study on 27 December 2026. The [earlier forecast](../forecast/README.md)
was successful at a price of one energy unit with probability expressed
width / 128 on every decision. We want to know whether a growing
population can accumulate depth without using it when that
price falls. Keep the two forecasts and both outcomes fixed.

## Single change and pairing

Use 256 new independent keys 3920000071 + 19763i, i = 0,…,255.
Compare them with earlier keys before running. Every key gets the
[paid move protocol](../PLAN.md) at lag seven, width cap 12, prepared
foragers, supplied signs and clock, mutation throughout and a personal
charge from the first decision. **Change the charge probability to
width / 256 throughout.** Keep the same random address and use its low
eight bits in place of its low seven. At fixed identity, time and width,
every new charge would have been a charge at the old price.

For each fourth index starting at zero, also run the unmodified /128
history on the same initial key. These 64 paired references estimate the
impact of price on the same starts. Do not extrapolate paired results
from the full 256 compared to a historical sample. Repeat indices
0, 64, 128 and 192 at both prices with the alternate compiler settings
and require byte agreement. Execute all assigned cases. Retain all
failures, including populations lost before the switch. Retry technical
failures only on the same inputs. If interrupted, retain the available
cases separately and draw no complete-panel conclusions.

## Forecast before inspecting outcomes

Use only the first 24 developmental windows through tick 57,600 from
each raw file. Seal the predictions in Git **before examining the
challenge results**. The simulator can write both phases together.
Use the [same reader](../forecast/predict.py), sampled matched sign
probes on ticks 7 modulo 19, last three 2,400-tick mild windows,
including movers. Flag when 200 times (positive-only gathers minus
negative-only gathers) is at least three times eligible probes with
at least one probe. Separately flag when three times the number of
agents with depth ≥7 at the switch reaches the living population, with
at least one agent. Do not tune either rule.

Intact success requires a living population at tick 72,000. Specific
success also requires living populations with signs six and eight each
replaced separately, and extinction with sign seven replaced. Preserve
real memory updates in all four challenges. Repeat the previous scoring
substitution with a separately keyed fair sign which may equal the
original. Treat missing opportunities after extinction as failures.

## Decisions and calibration

Use one family of six tests. Multiply each exact p by six, cap at one
and require adjusted p < 0.05 in the stated direction. Report each
decision separately. A key, never a branch or decision, is one unit.

1. For each outcome on all 256 cheaper histories, test enrichment among
   response flags with the original upper-tail Fisher test (two tests).
   Require a higher observed success fraction in flagged histories.
2. On those histories, compare response vs depth **correct classification**
   separately for each outcome (two tests). Use two-sided exact sign
   tests on disagreements only. Expect response to win more often.
   Also show both error types since failures may dominate accuracy.
3. On 64 pairs, compare cheap vs standard at switch depth fraction and
   intact survival (two tests). Expect a higher fraction and more
   survivors with lower charges. Use the same two-sided sign test,
   coding depth zero on extinction. Compare exact fractions.

Make no claim of equivalence for a missed test. Report errors,
attrition, challenge durations, substitutions and calibration for
both forecasts and both outcomes. For descriptive calibration, fix
each flag group's predicted probability at its historical observed
success fraction from the previous 256, with no fitting to these
keys. Show forecast versus realized rates by group and mean squared
probability error over all keys, with the historical overall rate
as a constant comparator. Report the 64 references separately.
Calibration need not travel even if enrichment does. This supplied
task does not test the independent evolution of its cues or individual
learning.
