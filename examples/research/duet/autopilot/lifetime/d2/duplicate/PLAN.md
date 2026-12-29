# Can single changes reach the selected confidence table?

29 December 2026 · Post-selection exploration · [Confidence law](../confidence/PLAN.md)

The one- and two-magnitude winners are known. Pin this finite graph
calculation before examining accessibility. Start at the one-magnitude
winner (−1,+1). Copy it to both rows of a two-magnitude table
(−1,+1,−1,+1). It still starts at +1 and never visits magnitude two.
Retain the frozen target (−1,+2,+1,+2) even when a different training
law or cost changes the optimum.

Use the same fair signs, 1/8 independent noise and two hidden reversals.
Compare three phases of 32 offers with three of 20. Compute exact
expected ledger energy for all 256 tables by both prior readers. Use
three prices for each law.

* Free storage.
* One additional unit per 96 offers, prorated, when magnitude two is
  reachable under the table from +1. At this noise both gain and loss
  can occur. Charge the whole prorated price once reachability holds.
* The same prorated price on every duplicated table, including an
  unused row. The original one-magnitude table pays nothing.

At each proposal draw one of four entries uniformly and replace it by
one of the three other signed values uniformly. Retain every strict
improvement. Reject losses. Accept ties with probability 0, 1/8 or 1,
including different encodings with identical policy. Rejection consumes
the proposal. Compute exact first-hit probabilities by 3, 12, 48 and
192 proposals for the frozen target, any global optimum within the
two-magnitude class and any strict improvement over the parent score.
Distinguish starting at the duplicate from first having to accept a
single duplication proposal from the parent. There is no second
duplication attempt. Report conditional probabilities and the
duplication acceptance factor separately.

For strict and nondecreasing paths, report reachable counts, best
reachable score, frozen target reachability, shortest paths and first
changes that can lead there. Check every one-entry neighbor and
all 54 simultaneous two-entry replacements at the duplicate. Count
improvements and which can lead to the target. No two-entry jump
enters the proposal probabilities.

This deliberately small graph assumes selection on exact expected
energy and a specified table representation. It gives no W32
mutation rates, population dynamics or evidence of within-life
structural change.
