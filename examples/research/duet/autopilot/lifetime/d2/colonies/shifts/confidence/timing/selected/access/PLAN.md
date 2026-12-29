# Is a stronger rule one mutation away?

This follow-up is planned after observing that After draw 13000136
trails a simple four-state rule in [isolated lives](../isolated.csv).
The earlier placement and order edits and their effects are known.
Freeze the full census before evaluating other proposed neighbors.
Use only copies. There is no selection, fitting or population replay.

Flip each bit from 0 to 167 exactly once, least significant first in
each of 56 octal digits. Retain all proposals, rejecting action masks 2
and 5 without retry. Independently propagate the probability of every
surviving energy, private row and hidden sign through 192 signed offers
for each accepted table in both Between and After. Start at row zero,
energy 64 and a fair hidden sign. Use independent fair signed cues,
1/8 payment errors, and a 1/5 chance of one through five uniform blanks
after each offer except the last. Between switches with probability
5/128 only between consecutive signed ticks. After switches with
probability 5/32 only after a pause. Every gather gains 9 or loses 10.
A blank gather always loses 10. Refusing costs one. Stop at energy zero
or below and charge lethal overshoot. No birth or mutation within a life.

Check survival, mean net energy and ticks against all 12 reference
rows at switch shares zero and one. Include all 16 simple rules from
the [utility design](../../utility/PLAN.md). Compare separately with
the stronger of the two named strength and gap-reset controls and
with the full simple set, taking the highest energy and survival
separately. Also report the direct gap-reset comparison in After.

Count proposals that improve on the original in energy, survival and
both. Repeat against the benchmarks by ecology. For joint success a
single proposal must improve both outcomes, exceeding the reference
by more than 1e-7 energy and 1e-9 survival probability. Count overlap
across ecologies. Show the largest effects and ties. Test every accepted
table on the two original [fixed A histories](../../order/SEPARATION.md)
with all five lengths, opportunity and reward controls. Count benefits
with both splits preserved. Predict some beneficial neighbors but no
single proposal beating the best simple rule on both After outcomes.
An isolated advantage need not improve family persistence.
