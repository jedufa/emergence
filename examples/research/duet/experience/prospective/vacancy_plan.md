# Did the vacancy drive the reversal?

Follow up the [childless carrier](CHILDLESS.md) in the same selected
world 3670150464. We know the outcomes with and without the edit at
birth 98034 and with replayed actions. We have not tried changing the
allocation of the vacancy. Keep the question local to this one history.

## One allocation decision

Start at zero with the original prepared founder settings. Reproduce
the intact and prevented runs unaltered. In the prevented world 98034
dies on completed step 32,437. Slots 253 and 496 are both free when
the birth allocator runs. On just that step in a disposable copy of
the serial kernel, change which of the two slots the allocator may
use, or in which order it considers them. Leave its ordering of
eligible local proposals unchanged. Stop reserving the slot immediately
after that step. Keep the deaths, actions, gathering, fields, mutation,
normal birth payments and all further dynamics. Never inject an agent,
edit a choice or restore a state after the intervention.

| Branch | Carrier edit | Slot of 98040 | Slot of extra birth 98041 |
| --- | --- | ---: | ---: |
| intact | Kept | 496 | No extra birth |
| prevented | Reverted | 253 | 496 |
| reserve253 | Reverted | 496 | No extra birth |
| reserve496 | Reverted | 253 | No extra birth |
| swap | Reverted | 496 | 253 |

The primary intervention is reserve253. Reserve496 changes capacity
while holding the original prevented slot of 98040 fixed. Swap changes
slot order with both births allowed. Do not equate an array slot with
a site on the grid.

## Checks and reporting

Require both untreated 28-window series to match the previous trace.
Compare unmodified and disposable builds on untreated branches byte
for byte at the recorded boundaries from the carrier birth through
step 32,438 and at all 15 subsequent windows. Include native state
and living added chromosomes, working states and recent history.
Verify equal pre-allocation choices and deaths across the four
prevented branches and the intended placements and parents at the
turn. Check that the ordinary payments to the parents are the only
differences in surviving pre-existing agents' balances at that step.

Record parent 97001's next action and the next committed birth.
Show when a withheld slot is first used again, who receives ID 98041
and whether the same remote parents reproduce again. Compare the
first post-release differences in other agents' actions among those
already present before the intervention through step 32,945. Also
compare all subsequent births and deaths ignoring array slot order,
and report all endpoints at 72,000 or extinction. A recycled ID in
different histories need not denote the same child.

Call the extra birth necessary for the **extinction by 72,000 in this
comparison** only if both reservations restore survival and both
two-birth branches die. Report any sensitivity to slot placement or
changed extinction times even if survival does not return. Withholding
one birth jointly changes parental reserves, occupancy, the next ID
and later mutation addresses. This intervention cannot isolate those
mechanisms or establish what would happen in other worlds. The
carrier's own different choice and local consequences remain in place.
