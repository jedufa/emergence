# Does one edit distinguish two pasts that used to give the same vote?

This retrospective controller check follows the [two routes](RESIDUAL.md).
We already know 202 changes via inputs and 230 via outputs on the
36 eligible recorded decisions. Some observations recur. The other
18 have no room. A change at one decision could result from a
constant preference. We want to know whether a change could also
discriminate among previously indistinguishable histories.

For each eligible side consider the exact 130 proposals as before.
Pair that agent's real balance sequence with every **different**
sequence of the same available length and latest balance in the
[pooled source histories](../../../linkage/pivot/histories/PLAN.md)
at 57,600, using the latest entries of longer histories. Keep only
pairs whose original controller has the same entire vector of hidden
signs. Hold native score margins, pairing, gain and tie rule fixed at
their observed values. This guarantees the original choice agrees
across a pair. It does not imply that the two histories could actually
occur in this situation or for this agent.

Report separately by edit route how many proposals have at least
one matched alternative, split a terminal sign, split the winner,
and both change the recorded winner and split the winner. Keep
the earliest lexicographic witness for each successful proposal.
Check witnesses by a second, dense recurrence. Count unique agents
and unique controller, history and native margin combinations.
Preserve repeated observations, zero opportunities and all null results.

An output edit alone must have zero splits because it reads the sign
of an existing computation. An input edit might enable a new
distinction. This compares possibilities in a selected archive.
No statistical test, agent reward, prospective forecast or evolutionary
success is attached to these counts.
