# CPU D5-C restart fixture plan

This engineering check reuses the historical
[recurrence panel](../../../experience/duplication/recurrence/data/panel.csv).
Select the first 15 entries in file order with positive `connected`, plus
the single normal-branch survivor (2937091394). Include the first row
(2936001787, extinct before the first full block) separately. Keep every
assignment and failure. Do not select fresh origins or estimate prevalence.

Use each of the two historical native builds with its original mutation,
fee and observation rules. Follow the unperturbed path for 24 development
blocks of 2,400 ticks and a normal challenge of up to 14,400 ticks.
Designated disk joins occur after complete blocks, with zero simulation
time elapsed between saving and restoring.

1. Take the first block from 2 through 22 whose last tick delivered a
   newborn. Verify a live newborn with a fresh trace.
2. Take block 23 at tick 55,200. Require living feedback with nonzero
   hidden state and at least seven prior observations.
3. Take block 24 at tick 57,600, immediately before the pressure switch
   from 144 to 384, mutation freeze and change in fee allocation.

For each living history compare a continuously running native process
against an independent history interrupted three times. Save state to a
local temporary directory and kill the interrupted process after each
complete save. Start each successor from disk without simulating the
prefix again. Fail on missing joins. Compare exact state bytes at each
join, upon decode and re-encode, and at the final tick. Compare next
actions and counter-based draws, archive hashes for the opening, entry,
normal endpoint and both private histories, tick and cost accounting, and
both builds. A dead history stays dead and produces no restart. Exercise
rejection of damaged and incompatible checkpoints. Retain compact receipts
only after successful verification. This demonstration makes no claim
about learning, adaptation, the effect of recurrence or GPU continuity.
