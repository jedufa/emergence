# How far back did an earlier balance change an actual motor choice?

28 December 2026. Registered before this recount. The [surviving CPU
history](../inheritance/README.md) contains 487 endpoint members from
one selected population, two with no decisions. The diagonal connections
on this historical route permit persistence beyond six updates. On
the [GPU route](../../../experience/erg_memory/horizon/PLAN.md) a
fixed six-row triangular controller has a shorter theoretical bound.
This diagnostic does not treat the two models as equivalent, and uses
no new evolutionary runs.

## Design

Verify the archived choices and strand transmissions. For each recorded
decision, use the individual's own zero-state controller from birth,
all factual preceding end balances and the archived seven ordinary
scores. Reproduce the actual winner, with the original first-maximum
tie rule. Compare it with the following one-decision alternatives.

* Erase private state before replaying only the latest k balances. Call
  this a reset. It removes the entire preceding context. A change alone
  could depend on an artificial initialization.
* Instead of resetting, keep the full prefix and replace balance k+1
  (in recency order) by balance k. This makes one adjacent difference
  zero and leaves all k recent updates unchanged. Count factual ties
  in the input separately. This changes exactly one earlier value when
  those readings differ. Do not edit feedback following a choice.
* Keep all other inputs fixed. As an additional paired diagnostic, change
  that older balance by one point up versus one down with a floor of one.
  Allow even an energy value not attained on the factual path. Record
  separate denominators. Scores may move without changing an action.

Report k = 1, 2, 3, 5, 6, 8, 12, 16, 32, 64. Require at least k+1 preceding
balances for each contrast. For each report the number of people exposed,
decisions, hidden changes, score changes, winning changes, strict changes
with no tie on either side, and people with at least one such change.
Record the first witness by UID then choice index. Verify a second
implementation against all witnesses and fixed sampled negatives.

**Primary question.** Can a single replacement alter a strict winner
after six more unchanged balances in this historical sample? Predict
at least one such case given the diagonal route. A count of zero fails
the prediction. Report the other windows descriptively. One observation
does not identify the maximum memory lifetime over possible histories.
Keep resets distinct, and do not count siblings or decisions as independent
replications. A change in one isolated score comparison says nothing about
the physical feasibility, reward or fitness of another life.
