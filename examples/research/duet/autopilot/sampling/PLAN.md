# Three recovery probes per eligible context

This protocol adds a sampling comparison to [the recovery study](../recovery/PLAN.md). Its design uses the known A timing endpoints. It was written before B recovery data were available. Freeze this document and policy.py unchanged for B through E. The selected variable and threshold must come only from the completed A fit. A is a calibration and execution check.

## Decision rule

Each context is one selected founder origin on its original food field or on one additional field. Keep the two groups separate. Always charge both control branches. Probe only if intact survives and sustained loss dies. For each eligible context the five signed margins come from the sustained-loss trajectory at 256, 320, 384, 448 and 512 ticks, before use of each restoration outcome. A margin is twice the feature value minus the fitted doubled threshold, with duration negated if selected. Zero predicts survival.

All three schedules purchase 256 and 512 ticks first, in that order. Each purchases exactly one of the remaining three durations. No transfer of results across contexts is permitted.

* **Fixed** purchases 384.
* **Nearest** chooses the smallest absolute margin, breaking ties by proximity to 384, then shorter duration. It never uses the two answers to choose the third probe.
* **Adaptive** uses the endpoint answers. If they differ, probe nearest. If they agree, first consider only interior durations where the forecast contradicts that common outcome. Among them probe nearest. If there are none, revert to nearest. This tests where a flat observed response and the learned rule disagree. It makes no assumption that longer loss must be worse.

Both comparison arms use the same observations for a shared request. Each strategy is replayed separately against the finite grid. No query adds an experimental observation. An identical third choice is an informative tie. Count how often the adaptive decision differs from either comparator. Count repeated keys only once in the evidence inventory.

## Scores fixed before evaluation

The primary result is the fraction of eligible contexts in which the schedule uncovers at least one erroneous A forecast. Average context indicators within origin first, then average the origins with eligible contexts, separately by field group. Show the paired adaptive wins, losses and ties against each comparator, and the same result for the five-duration grid. Also show how many error-bearing contexts and individual incorrect forecasts were missed, and how many contexts contain a longer surviving pulse after a shorter fatal one. These are descriptive endpoints. Do not equate higher error yield with more accurate predictions.

Report sampled starts, challenge entrants, eligible and selected origins, attempted and failed controls, tested fields, distinct pulse requests and observed ticks. Include ticks used by controls even when pulses were skipped. Charge both original controls in each hypothetical schedule, even if they had already been measured at survey time. Exclude founder development, earlier campaigns and execution overhead. Equal numbers of branches need not take equal compute. The reference campaign paid for all five. A projected saving is not a measured runtime speedup.

Negative controls must include a perfect forecast with no reported errors, a hidden nonmonotone exception and an outcome-changing test that affects a later choice only when the changed answer has been purchased. Reject unavailable, duplicate and over-budget queries. No inference beyond the small selected sets or the five durations is intended.
