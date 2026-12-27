# Identical founders, different strength of the action bias

All 1,024 [unforced](../unforced/PLAN.md) bare-policy cases had births,
yet no child became a parent. Recovering the random action weights hidden
by the initializer changed that dramatically. Can we keep even those
overwritten genes and move the result by changing just one feature?
This is a new CPU treatment. It preserves the native initial row byte
for byte. The decision law and ecology are experimental.

## Freeze

Use 2,048 new origins, 3300000041 + 32771 × i for i from 0 to 2047.
All arms of an origin use the same seed. Keep every failure. Retry
technical failures only with identical inputs. The smoke check used
1050000013, an old development seed outside this panel. During the check
we corrected a split CSV line before starting any panel cases.

Start with zero additional loci, the ordinary [growth](../growth/PLAN.md)
hazard blocks, energy sensor, resizing from zero to six and ancestry
tracking as in [empty](../empty/PLAN.md). Keep founder layout, reserves,
energy, traits, both policy chromosomes and their packed expression exactly
as initialized by the W32 kernel. Compare the entire state to a fresh native
initialization in every arm. One policy intercept on each copy is +100.
No forager policy is installed. There is no human selection, transfer,
restart, founder substitution or policy reset.

Scale the constant input of every living agent to 32 (native), 1 or 0
for the whole simulation. The +100 contribution then has size 3,200,
100 or 0. This scales **all** action intercepts, including other random
weights and later mutations. All other features retain their own scales.
In the zero arm these genes remain heritable but their intercepts make
no score contribution. Apply the difference on top of the original
controller at scoring, including the matched gain/loss probes. Neither
the genomes nor stored expression are edited for this intervention.

Preserve state for 57,600 ticks at risk 144/1024 then 14,400 at 384/1024.
At the boundary also try a copy restricted to the most recent energy
reading, repeating it through the available history only for scoring.
A single-world replay runs only the intact path.

## Eleven paired tests

For each of 0 versus 32, 1 versus 32 and 0 versus 1, compare the probability
of a nonfounder parent by tick 2,400, a surviving population at 2,400
and survival at 72,000. For 0 and 1 compare intact versus restricted
survival at 72,000. Use two-sided exact sign tests of discordant origin
counts with Bonferroni adjustment for eleven contrasts. Report directions,
wins, losses, ties and adjusted p. Require adjusted p below 0.05 for any
claim of a difference. Survival examples and timestamps are descriptive.
A gain setting that helps establishment might still worsen long-term
survival. A favorable history result is specific to its gain setting.
This cannot test the historical GPU transition or the advantage of zero
initial loci over one.

```bash
b=examples/research/duet/experience/bias
python3 "$b/study.py" bias.csv --jobs 2 > effects.csv
python3 "$b/study.py" bias.csv --check > checked.csv
python3 "$b/study.py" solo.csv --one 0 --constant 1
```
