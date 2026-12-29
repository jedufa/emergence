# How far is a solution from direct search?

29 December 2026 · [Exact questions](../../association/protocol.py) ·
[Construction](../represent/PLAN.md)

The constructed order solution shows that six rows suffice on the
imposed readings. No witness, archived weights or winner is an input
to this search. Test both level and order independently. In each
restart draw a fresh six-row triangular circuit, with each sensor
and each signed link (including each diagonal) sampled uniformly
from −1, 0, +1. All other loci are zero except for readout. Use
ordinary scores zero and one legal strand. Answer all eight questions
at neutral gaps 6 and 7 from reset with one circuit and readout.
Strict success means 16 unique correct seven-action wins.

For each family run 64 restarts of each of these methods, each capped
at 32,768 hidden circuit presentations. Use the same starting point
across methods. Stop a restart at its first solution.

* Independent redraws.
* Change one effective sensor or link by one step, staying within the
  ternary range. Keep a proposal if at least as many of the 64
  oppositely labelled pairs have distinct final signs. Break ties in
  favor of a greater number of oppositely labelled pairs with distinct
  final values. Retain neutral changes.
* Use the same edit, adding a stronger test before those two rankings.
  Maximize the number of ordered pairs of cases (including self)
  for which the target-oriented sign vectors are both nonzero and
  are not opposites. This checks necessary conditions for any strict
  zero-offset readout. Retain neutral changes as above.

For **every** presentation satisfying the necessary conditions,
intersect all constraints over the 7^6 integer gather readouts
with weights −3 to +3. Use their negatives for rest, zero for the
other five actions. Report first solutions and total presentations.
This grants an oracle for the readout in all three methods.
It does not estimate mutation probability or ecological fitness.
A null is specific to the budgets, representation and search methods.

Replay all reported solutions with the existing dense strand reader.
Test each on gaps 0 through 40, on consequences 13/83 and 18/78,
on cue levels 23/73 and 30/66, and with one neutral reading replaced
in turn by 36 or 60 in each of the two training gaps. Require all
questions across both gaps for each amplitude or distraction condition.
Keep counts by method, distinguish repeated designs and exact signs.
Show the effect of deleting diagonal links and of resetting before
the question. In a six-row feed-forward chain, no exposure can reach
either long-gap answer. None of these probes influences acceptance.
A zero or tied score is a failure even if native tie-breaking agrees.

These are deliberately optimized tests of computation in isolated
copies. The imposed scalar input still differs from current scent.
There is no physical benefit or claim of evolved learning in this test.
