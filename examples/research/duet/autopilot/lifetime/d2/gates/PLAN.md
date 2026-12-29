# Which interactions are necessary, and can single edits find them?

29 December 2026 · [Interrupted ledger](../ternary/PLAN.md) ·
[Native baseline](../native/README.md)

A truth-table bit can encode a conjunction in one edit. Use a second,
small representation in which each coefficient is an ordinary signed
integer and no lookup entry is independently adjustable. Treat this
as a finite mathematical diagnostic, separate from W32 genomes and
population simulations. We know the previous optimum. This is a
follow-up to understand access to its behavior.

## Finite circuit

One private sign h starts at −1. Current cue x is −1, 0 or +1.
After a choice, g is +1 if net energy rose and −1 otherwise.
No clock, label, quality signal or action indicator. One ternary
coefficient (−1, zero, +1) per term in the following two sums.

* Gather for a strictly positive score on [1, h, x, hx], rest
  otherwise. A tie favors rest.
* Update h from the sign of a score on [1, h, x, g, hx, hg, xg].
  Exact zero keeps the prior h.

Enumerate every one of the 177,147 circuits. Compile to the same
two tables as before with state zero for h = −1. Use the same
energy ledger and the already fixed training and transfer schedules
for comparability. Do not initialize with a selected controller.
Report strict margins and all ties separately for the best codes.
A tied update that preserves state is part of the specified circuit.

Compare the following classes by maximum training net and counts of
codes. In every comparison leave the same 11 mutation addresses.
Inactive terms remain encoded, receive proposals and contribute zero.

* Full interactions.
* Remove the action product only.
* Remove all update products only.
* Remove both kinds of products.
* Remove current cue from the update, including products involving x.
* Remove feedback from the update, including products involving g.
* Drop each update product alone.

For each class report the best energy and number of encodings tying
it. Also report unique effective encodings, distinct truth tables,
smallest number of nonzero active coefficients for a best code, and
whether a fully tie-free best code exists on every reachable local
input (any cue, either sign, physically possible outcomes for the
chosen action). Verify the simplest optimum, breaking ties in the
order −1 then zero then +1, against the scalar ledger. Recompute
all complete optima on the prior 12-blank schedule, reporting
the worst as well as the best without choosing on it.

## Mutation and selection model

Start at all-zero coefficients. Each opportunity chooses one of 11
positions and an increment ±1 uniformly. Reject out-of-range edits
and fitness losses. Always accept improvements. Compare equal net
acceptance probabilities 0, 1/8 and 1. Propagate probability mass
over the full state graph rather than drawing a few fortunate runs.
Report mass on the highest training net, positive training net, the
mean net, and expected active coefficients after 0, 1, 4, 16, 64,
256, 1,024 and 4,096 proposals. Also condition the full-acceptance
case on a uniform initial draw. Report one shortest weak uphill
path from blank, or prove that none exists. Verify a shorter prefix
independently. No training label other than final energy is used.

Test an additional per-wire debit of one energy unit per 32 turns,
using the exact comparison 32 × net minus nonzero coefficients times
training turns. This is a sensitivity test on ranking only. It
does not change the local feedback or simulate deaths. Also report
fixed overhead cases by subtracting a constant per turn from all
nets. No credit for beneficial complexity is supplied.

Predict the full circuit can equal the table optimum. Predict removing
the action product or all update products prevents this. A weak
path from blank need not have high probability. Predict positive
optimal mass with neutral drift and none under strict improvement
from blank. A positive wiring price may prevent the first neutral
step. Keep negative outcomes. Directed fixation in this hypothetical
edit model is not evidence that a W32 lineage evolves this rule.
