# Secondary checks fixed before the large-panel outcomes

28 December 2026. The first large panel is in progress. Only workload
counters have been observed. These tests are exploratory. Spend remaining
GPU time on them after the primary growth comparisons, subject to admission.

## Overlap and sensitivity

The original 38-founder overlap job stopped on a device telemetry hold
without a committed row. The [smaller intersection plan](plans/intersection.json)
keeps the original question and the contrasts we still need. It uses
a new job and leaves the held job unchanged. If unavailable, give bounds.

The first cross-role key collision occurs when index 792 enters the
zero-based schedule. Use the first 792 pairs as a key-disjoint sensitivity
sample. Subtract the known first 38 to analyze 754. Compare the directions
of the registered loss differences on [copy](plans/copy792.json),
[fresh](plans/fresh792.json) and [blank](plans/blank792.json) if time
permits. These are nested subsets. With few successes, a zero count
will be inconclusive for generality. Show the complete 8,192-panel
answers even if the subset differs. The larger tests have priority.

## Time alive under challenge

Binary end survival can hide changes in how long a population lasts.
Use the total ticks executed after the challenge starts, capped at
14,400 per entrant and zero for early deaths. Compare the same 8,192
copy histories, including the pilot, in the same order. No selection.
These repeated measurements are for new contrasts and work accounting.
No estimates of individual lifetimes or per-founder dispersion.

Write C for intact copy, L for scoring substitution, W for withdrawal of
all marks, R for third-row withdrawal and X for row exchange. For each
symbol let T be the sum of development and challenge steps in that arm.
[Logical work](../cuda/production.py) adds development on every row,
even when the hardware shared it. Development is identical for these
five arms. Physical work, elapsed time and power cannot replace T.

- [W + L](plans/mark_lag.json) and [W + C](plans/mark_intact.json)
  directly identify C − L by subtracting panel totals. Predict C − L > 0.
- [R + L](plans/row_lag.json) and [X + L](plans/switch_lag.json) complete
  the system. The five-arm logical total minus (W + C), (R + L) and
  (X + L) equals −L. Solve L first, then W, C, R and X. All pairwise
  differences cancel the common development term. Predict L below
  each structural arm. Also expect more losses than gains in each
  direct survival comparison of L against a structural arm.
- Use only if all common arm counts, native assignments, engine and
  workload checks agree. Report C − L from the first two panels even
  if time precludes the others. Require 0 ≤ T ≤ 8,192 × 72,000 and
  a feasible common development sum given entrants and full survivors.
  Never infer absolute challenge duration from physical work alone.
  Report differences in ticks and per common entrant. No p-values.
- Bound the part of each duration difference attributable to worlds
  that die in both arms. Common survivors contribute zero. Each
  survival flip contributes at most 14,399 signed ticks, because both
  branches entered. If the total advantage exceeds this allowance
  for every favorable flip, a duration gain among joint terminal
  failures is mathematically necessary. Otherwise leave it unresolved.

A hold creates no outcome. Keep any incomplete prefix separate. Report
untested hypotheses, including any panels omitted to stay within the session.
