# When does the mating threshold matter?

Design based on the completed [fertility replication](../fertility/RESULTS.md).
Of 1,399,861 extra births under easy eligibility, 1,399,794 occurred in
the first 28,800 ticks. The remaining 67 are the net difference across
the final 28,800, not a per-world equality. The split is exploratory.
We have not opened the new histories. The reciprocal futures study is
running. It reuses the 96 original pairs and is distinct from this one.

## Split at the midpoint

Use 64 new seeds 4220000009 + 10391 × i for i from 0 to 63.
Keep ordinary capacity 512, four cardinal neighbors, clock, prepared
policy, 256 foragers, 30 initial balance, empty memory, ceiling six,
free storage, mild interleaved hazards at 144/1024, payment 15 per
parent and no influence of observer tests as in [the main design](PLAN.md).
Each origin spends 28,800 ticks at 40 or 60 and the next 28,800 at
40 or 60. At the end everyone uses 60 for 14,400 ticks with risk
384/1024. Include the two-reading alternative at the challenge.
Do not reset fields, population, history, time or mutation. It is
permitted to reuse an exact copy of the midpoint for both matching
continuations. Keep every seed and every extinction.

## Can an early rule leave a persistent advantage?

Each seed gives four correlated histories. For outcome Y, the early
contrast is (Y60,40 + Y60,60 − Y40,40 − Y40,60) / 2. The late
contrast is (Y40,60 + Y60,60 − Y40,40 − Y60,40) / 2. Their difference
is Y60,40 − Y40,60, a comparison of the two opposite sequences with
equal time at each threshold.

For each of three contrasts (early, late and early minus late) predict
positive effects for survival and late mild response as defined in the
main plan. Include two tests comparing 60,60 minus 40,40 for the same
two outcomes. Include two more tests of fewer births per 28,800 ticks
at 60,60 than at 40,40, one in each half. Ten tests together. Use
two-sided exact sign tests dropping ties, multiply by ten, require
positive direction and adjusted p < 0.05. Require both survival and
response for each claim about timing. The absence of a significant
difference in births does not establish equivalence. Report the two
half birth totals and turnover rates, the response, the 0.25 flag,
intact and restricted survival, and paired effects including ties.
A threshold switch has many consequences. This is a timing comparison,
not an isolated intervention on the number of births.
