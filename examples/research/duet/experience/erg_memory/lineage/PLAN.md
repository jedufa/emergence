# Does one kind of memory growth leave its successes more fragile?

Exploratory plan, 28 December 2026. Registered while the separately
planned fresh_marks panel was running, before observing its outcomes.
The [ordinary and exchange tables](../exchange/README.md) and each
withdrawal versus its own ordinary rule are known. Use the same
8,192 fixed simulated origins with all early deaths. These are repeated
counterfactual branches. No new origins, fields or replication.

## Measurement

Use B, C and F for ordinary blank, copy and fresh signs. Prefix X means
row exchange at challenge births. W means withdrawing all marked input
and incoming link placements once at challenge entry. R means withdrawing
marked placements only on physical row three. Withdrawal changes the
expressed controller and recomputes affected private states. It cannot
undo development. Exchange can change which eligible rows are donated.
It preserves the first row, strand length and unmatched suffix. These
are interventions at different times on different mechanisms.
[Implementation](../../cuda/genes.hpp) and [state](../../cuda/overlay.hpp).

Complete the pair counts for B, C, F, XB, XC, XF, WC, RC, WF, RF.
One common control per native panel. The separate WF versus RF
measurement plus these four control lists supply the 26 missing edges
once. They repeat marginal counts, not paired edges.

* [All fresh marks](../plans/wf_links.json), WF against B, C, XB, XC, XF.
* [Fresh row three](../plans/rf_links.json), RF against B, C, XB, XC, XF.
* [All copied marks](../plans/wc_links.json), WC against B, F, XB, XC,
  XF, RC, WF, RF.
* [Copied row three](../plans/rc_links.json), RC against B, F, XB, XC,
  XF, WF, RF.

Match the [session rules](START.md) and the original margins. Check
all 45 edges, each feasible triple and the full set of margins with a
nonnegative integer witness. Use all previous failure records. A held
job cannot supply a missing result. Leave a quantity open if coverage,
verification or admission fails. Preserve evidence and check owner
priority at each launch. No use of private identity or estimates of
independent mutation probabilities.

## Which interventions change the same outcomes?

Let d be the number of differing binary outcomes in a pair of conditions.
For an ordinary condition A and treatments U and V, exactly

    M = (d(A,U) + d(A,V) − d(U,V)) / 2

origins change outcome under both treatments relative to A. The two
changes necessarily have the same direction within each such origin.
Compute this intersection, union, both exclusive cells and the range
of paired losses and paired rescues. Predict for **each** growth rule
C and F that a strict majority of its R flips also flip under W,
but a strict minority of its X flips also flip under W and a strict
minority also flip under R. Zero denominators are inconclusive. Ties
fail. We know the W, R and X flip counts relative to ordinary growth
are 35, 17, 26 under C and 36, 22, 19 under F. The intersections are new.

For each of W, R and X compute the signed concordance of the changes
under the two growth rules. For instance, for withdrawal sum the
products (C − WC)(F − WF). Predict that shared directional changes
outnumber opposite changes for W and R. A zero fails the prediction.
X is already measured and serves only as a reference. Zero may also
mean no origin changed under both rules. Report bounds on the number
of origins contributing in each direction.

## Does the winner keep winning under every treatment?

Call an origin robust for copy alone if C, WC, RC and XC all survive
and F, WF, RF and XF all fail. Reverse the roles for fresh alone.
These are separate branches, never a sequence of interventions.
Among 141 ordinary copy-only successes against fresh, predict that
more than half remain robust for copy alone. The older evidence
guaranteed only 62 by direct subtraction of all possible flips.
Also predict more robust copy-only than fresh-only origins, testing
the signed difference directly. Report both counts excluding all
success under either blank condition as a secondary comparison.

Use all 1,024 binary patterns and the 56 known totals (sample size,
10 individual counts and 45 pair intersections). For every endpoint
give an integer example and an exact bound on every pattern, following
the [six-way method](../exchange/BOUNDS.md). A rational bound and
attained example that meet after rounding prove an endpoint. Show gaps
if they do not meet. A prediction passes only if the entire range
supports it, fails if no compatible value supports it, otherwise is
inconclusive. Also bound the number succeeding across all ten, in at
least one, and surviving under exchange while both withdrawals fail.
These are identification ranges on a selected schedule. Developmental
deaths are observed as final failures. This cannot identify adaptation
within a life, environmental transfer or an advantage across fields.

## Independent duration check

The [previous exception job](../exchange/EXCEPTION.md) is unnecessary
for measuring the time contrast. Let K be B + C + XC + XF in logical
work, T the WF + RF sum from fresh_marks, and p and q the WF and RF
panel totals above. Then 2 XB = p + q − 2K − T. Require parity and
nonnegative integer work. Subtract the now known XB from previously
identified J and P to recover F and LB, then use A to recover LF as
in the [partial analysis](../exchange/PARTIAL.md). Recover WF and RF
separately. Check all redundant sums independently by elimination.
The held job's co-survival profile remains unavailable without its
own evidence. Test the original [duration predictions](../exchange/DURATION.md)
on the new evidence and distinguish time among common failures from
the total capped time across all assigned origins.
