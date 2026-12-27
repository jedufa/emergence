# Change what the population needs to remember

This exploratory follow-up selects all 24 living populations at 57,600
in the [native-row study](../bias/PLAN.md) before running any of the new
futures. Five had constant 0 and nineteen had constant 1. No two share
an origin. Include them regardless of their subsequent success or failure
in the prior challenge. The old seed 1050000013 is a smoke test only.

## One continuing path

Start again from the native row with zero additional loci, unchanged
intercept alleles and the **same reduced constant input** as in the
original run. Reproduce all 24 mild windows. Verify every overlapping
measurement against the earlier table and the [entire set of keys](cases.csv).
Continue the same agents and site fields at risk 144 per 1024, but now
the site hazard follows separate even and odd series. Each series has
eight observations per block. Maintain this rule for a further 57,600
ticks and then apply 384 risk for 14,400 ticks. Total length is 129,600
if alive. Keep the clock and inheritance including mutation running.
No change to the sensor, no hint about the switch and no restart.

## Same-age controls

From the same state at 57,600 continue with ordinary blocks at the same
risk for exactly the same elapsed time. At 115,200 challenge each of
the two prehistories with both ordinary blocks and alternating hazards.
The two histories thus receive identical future site schedules for each
test. For the switch followed by alternating hazards, try two more copies,
one restricted to two balances at scoring with repeated padding, one
replacing the third reading only by the second. Preserve factual updates.

Use paired exact two-sided sign tests of survival at 129,600, adjusted
across the four comparisons below by Bonferroni. No exclusions or retries
except for technical failures with unchanged inputs. Require positive
direction and adjusted p below 0.05 for each claim.

1. Does prior exposure to alternating hazards help on the alternating test?
2. Does keeping ordinary hazards help on the ordinary test?
3. In the first exposure group, does intact alternating survival exceed
   survival with just two accessible balances?
4. In that group, does it exceed survival with the third balance replaced?

For evidence of useful deeper history require both 3 and 4. Report signed
matched probes over the last three windows of the second mild period
under each rule, separately by origin. Eligibility and measurement lag
change with the rule, so these scores cannot measure improvement on an
identical test. Survival differences include changes to the site fields,
demographics and inherited policies. This test neither establishes
individual learning nor separates genetic from ecological carryover.
The full study denominator remains 2,048 origins per gain. This follow-up
concerns 24 established populations and cannot estimate the success of
a new search.

```bash
t=examples/research/duet/experience/timing
python3 "$t/study.py" timing.csv --jobs 4 --against bias.csv > effects.csv
python3 "$t/study.py" timing.csv --check --against bias.csv > checked.csv
python3 "$t/study.py" single.csv --one 0
```

The [gain experiment](../bias/PLAN.md) supplies bias.csv. The solo option
always takes the switched intact path and uses the zero-based row index
of cases.csv excluding its header.
