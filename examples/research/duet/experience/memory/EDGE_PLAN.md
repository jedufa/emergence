# Does lowering constant source risk by 8 in 1,024 prevent early collapse?

The first 82 completed matched-mean histories in [establishment](ESTABLISH_PLAN.md)
all transferred after constant 216 training. This looked unusually strong.
The original schedule comparison did not preselect a contrast of constant
216 against constant 224. Test it here on 96 new pairs, with no tuning
or stopping on their outcomes. Development used only 1050000013 and
1060000019. Use NumPy default_rng(190207), integers in [1900000000,2000000000)
with shape (96,2), checking uniqueness.

Run `python edge.py edge.csv --jobs 5 > edge-effects.csv`. Use
`--score-only` on recorded rows. Match the ranked single-reading
[establishment study](ESTABLISH_PLAN.md) including ordinary founding reserves,
mating at 31 during training, a 30-unit newborn, 15 per parent, local waste
transport, site persistence eight, both mutations and the actual host
transfer at risk 384 with eligibility 60 and native host reserves.

From identical source states compare constant 224 (ref1 through ref6) to
constant 216 (1 through 6) at tick 14,400. The schedule column identifies
the replication of schedule 2. Continue only 216 to 57,600 and test both
intact and duplicate-latest scoring on identical fresh host keys for 1,800
and 5,400 ticks. Keep all starts, assigning zero to absent donors. No
extrapolation from this design to strict training. No comparison of the
two risks for late outcomes in these new worlds.

Use 20,000 paired origin resamples with seed 190208 and Bonferroni
percentile limits for three contrasts. Compare 216 minus 224 on early source
survival. Compare intact minus duplicate on terminal host survival and on
children born and reproducing in the last 5,400 ticks. Require positive
lower limits for favorable differences. Report the exact surviving count
with a separate two-sided 95% Wilson score interval for the intact host,
including near the boundary where the paired bootstrap is uninformative.
This interval is descriptive. Repeat technical failures on identical inputs.
