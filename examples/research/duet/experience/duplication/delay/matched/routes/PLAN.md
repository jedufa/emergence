# Does an unchanged response predict survival without extra timing?

Exploratory D3-C forecast on 28 December 2026. **Written during the
[signal run](../signal/PROTOCOL.md), before reviewing any signal outcome.**
The fixed signal comparison, primary outcome, assignments, analysis,
exclusions and reporting stay unchanged. These additional calculations use
only its intake arm. This is a separate prediction exercise on the same
founders, with no significance test or new independent sample.

## What led to this prediction

The [earlier replay](../readings/README.md) contains 27 matched delay
entrants. At tick 57,600 we recalculated the relative motor scores of
each live agent from its own history. Replacing the third harvest with
the latest yielded exactly the same nonzero change with and without
extra timing in at least 26 of 512 live agents in four of the five
histories that survived both flattened challenges. None of the other
22 reached that threshold. One exception, 1687442348, survived both
with just one such agent. We chose the threshold **after** seeing these
cases. They cannot validate it. The earlier reference and the three
balance cases do not train or test the rule.

## Locked rule and evaluation

Use every one of the 128 intake assignments in original order.
A history without a live agent at challenge entry has no measurable
controller. Count these losses and retain their rows. They neither
enter the classification table nor count as easy negative predictions.
Include every entry with living agents, irrespective of intact survival.
Each founder has one target. Positive means living populations on **both**
the original and alternate fields after the 14,400-tick challenge with
extra timing flattened at scoring. Do not use any challenge measurement
as a predictor.

For each live agent at tick 57,600 reconstruct its row values from its
own most recent 18 updates or from birth if younger. Keep both strands,
recorded observations and age fixed. Compute the seven motor coefficients
times the sign of each row, summed over rows. Subtract action zero from
each of the six other scores. Work per unit of gain. Compute the vector
after replacing only the third harvest with the latest, minus the vector
without replacement. Compute this difference twice on that same stored
history, once with normal timing and once with all extra delays removed.
An unavailable third harvest contributes zero. Denominator A includes
every live entrant, even the young and those with identical readings.

- **Prediction.** Count S agents with exactly equal **nonzero** difference
  vectors in the two timing conditions. Predict survival if 20 × S ≥ A.
- **Simpler comparison.** Count B agents with nonzero differences under
  both timing conditions, regardless of vector equality. Predict survival
  if 20 × B ≥ A. Also report the result of always predicting loss.
- Report all four confusion counts, sensitivity, specificity and accuracy
  for each rule. Undefined fractions stay undefined. Report each miss
  and every false alarm with the denominator and both counts. Show how
  many predicted positives survived intact on both fields. Keep denominators
  separate from the primary signal comparison.
- For a useful pilot require at least four actual positives and eight
  actual negatives. Otherwise call it insufficient. With enough exposure,
  require sensitivity and specificity each at least 80% and strictly fewer
  mistakes than **both** comparisons. A miss remains a miss. Do not change
  cutoffs, add cases or adaptively drop any history.

Use at most four CPU workers. Verify the complete signal panel first,
then replay every live intake entrant under both original CPU builds and
check every row and digest against the tables. Require exact agreement on
the reconstructed counts and per-agent commitments. Stop on a discrepancy.
This is a post hoc proposal evaluated on previously unseen outcomes within
one running panel. It cannot certify the Autopilot, identify a necessary
mechanism or justify filtering any future assignment.
