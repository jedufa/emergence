# Give a current-level alternative the same time to evolve

The [independent study](../independent/RESULTS.md) found that 78 of 96
ongoing transfers survived after 57,600 training ticks. Blocking an
evolved circuit can leave the rest of the controller poorly calibrated.
Can a population that always had to work from its latest energy level
develop an alternative? This comparison was designed after seeing the
ranked results. We reuse all 96 independent pairs. A technical check used
1050000013 and 1060000019, which are outside the study.

Run `python threshold.py threshold.csv --independent fresh.csv --jobs 3 > threshold-effects.csv`
from this directory with the independent panel's fresh.csv. Append
`--score-only` for archived rows. Rerun a technical failure only with the
original keys and schedule.

Use the same initial conditions, native actions and information, mutations,
costs and challenges as the independent ongoing arms. The two new units
start blank. Give them the latest ending energy directly, its position
relative to the eligibility threshold 60, and evolvable offsets. Precisely,
the only input to unit i is sign(input allele sum) times (E − 60) plus
eight times the intercept allele sum. The two intercept loci occupy the
places used for ordering. The four link loci mutate silently. Existing
sign readout, motor weights and gain 96 apply. There is no link between
updates. This allows two moving boundaries and seven adjustable action
scores from the same observation. Check both extreme prior states and
the explicit expression for every living terminal genotype in each window.

This is a specific alternative with a different set of accessible functions
and effective loci. It has the same 22-locus length and mutational opportunities.
Native features such as current age and time remain. It cannot establish
a bound on all possible strategies without internal state.

Use all 96 starts with zero subsequent activity after extinction. Compare
ranked minus threshold on source survival, host survival and late breeders
at each of 14,400 and 57,600. Hosts run 1,800 then 5,400 more ticks. Count
distinct children born and themselves becoming parents in the second
window. The seventh contrast is the late minus early difference between
architectures in host survival. Pair by origin, resample 20,000 times
with seed 190204, and use two-sided Bonferroni percentile limits at
0.025/7 and the complementary quantile. Require positive lower bounds
on both late transfer outcomes to claim an advantage and separately on
the interaction to claim a widening survival gap. These are matched
follow-up comparisons. Their reference was already known.
