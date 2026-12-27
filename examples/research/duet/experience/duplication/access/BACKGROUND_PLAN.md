# Does the shared vote remain neutral when the template changes?

This follows the [shared-weight assay](SHARE.md). No natural pairing
or expression change is inferred from the archived sums. Study a
controlled change in the background where a duplicate is expressed.
A partner can change that background even if it supplies no new row.

## Reference and alternatives

Reuse all eligible source and endpoint controllers, equal origin,
individual and template weights and all three 729-history grids
from the [previous design](SHARE_PLAN.md). Keep all old motor sums
as observed before the split. Compare three ways to add a terminal
unit, keeping old row order and assuming no incoming partner row at
the new site.

1. Silent copy. No transfer and zero motor influence.
2. Stored twin. Transfer t = trunc(s/2) for each motor and keep a
   fixed copy of the template's current sensory and incoming signs.
3. Relative twin. Make the same transfer. Store the template index
   and zero deltas on the new strand. Compute its sensory and incoming
   signs from the **current** signed template coefficients plus
   deltas, taking the sign of each sum. Other incoming positions
   start at zero. Before any delta changes, equality should hold for
   every permitted background. This hypothetical reference operation
   needs added bookkeeping, stable indices and an intact pointer.

## Challenge

Change one sum on the old template, either its sensor or one of its
earlier incoming links, by one step of either sign. Enumerate all
positions and signs with equal weight. Clamp to the allowed summed
range −6 to 6. This intentionally includes changes that leave effective
signs unchanged. Apply that same change to the original controller
with no duplicate. Use the actual clipped recurrence.

Record the fraction of proposals changing the template's effective
coefficient, the fraction producing any change to a pairwise memory
score contrast relative to the changed original on the grid, and the
mean fraction of histories affected. Include separately proposals
that do change an effective coefficient. Verify exact neutrality of
the relative and silent alternatives. Check one-step input opportunities
for relative vs stored on the unperturbed background. Distinguish
opportunities on the original background from preserved neutrality
after it changes. Score changes can help or hurt. This is a stress test,
not a forecast of effects in descendants. Report any counterexamples.
