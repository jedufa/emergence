# One-bit readouts on fresh schedules in four historical W32 bodies

29 December 2026 · [Roadmap D2](../../../../../../../ROADMAP.md#d2-learning-within-one-lifetime) ·
[Physical reference](../../reference/README.md) · [Stock assay](../../ecology/SUPPLY_PLAN.md)

Use the four original reference entries, identical initial conditions
at 57,600, isolated copies and post-update stock 8. Retain the native
world clock, identities, sites, health, energy, upkeep, activity costs,
hazards, intake, mortality and all seven scored actions. Reuse the
fixed-policy calibration. Freeze the independently selected full and
best additive integer pairs in a separate record before generating
either evaluation schedule. No fallback table, fitting on these
outcomes, additional population or change to the production engine.

## What is supplied

Each readout starts at state zero. A 4-bit policy A and 8-bit transition
table T use the following bit indices, counting from the least
significant bit. Let I = 2 × state + 1 if the sensed scent is positive,
and 2 × state otherwise. Gather if bit I of A is set and rest otherwise.
After a surviving choice set state to bit 2 × I + F of T, where F is
one exactly when energy after the event exceeds energy before upkeep.
No food quality, schedule, switch or polarity enters the full rule.

On each disposable copy silence the original private motors and
replace only the expressed policy. Implement both cue signs in the
same native decision with opposite weights for rest and gather using
features 0 and 8. Give the other five actions zero scores. The intended
action must win uniquely. Keep the original internal dynamics and
fees. This is a supplied two-action software instrument with a one-bit
state. The table is selected outside the world. Nothing here establishes
that organisms can evolve this mechanism.

## New schedules and controls

Use two 64-choice schedules per original entry. For each packet
independently order the four sign pairs (−,−), (−,+), (+,−), (+,+)
by ascending SHA-256 of the UTF-8 string
`duet.d2.physical.v1/{family}/{seed}/{packet}/{index}`. Packet and
pair indices start at zero and use decimal integers. Break ties by
index. In family `single` present each pair once, with phases of
20, 28 and 16 ticks. In family `double` repeat each pair immediately
before going on to the next, with phases of 16, 32 and 16 ticks.
Both signs are balanced and orthogonal in every packet. Start once
with each polarity. The first sign is the scent. A gather is good
when this sign equals the starting polarity, reversed for the middle
phase only. Neither schedule is used in the optimization.

For each assignment run six copies from the same state.

1. Use the selected full table without intervention.
2. Use the separately selected additive comparator.
3. Keep the full table's state at zero.
4. Base physical food quality on the second sign instead of the
   delivered first sign. Leave physical feedback intact.
5. Force only the update input F to zero. Leave real energy intact.
6. Invert the full table's state immediately before the first
   decision in each changed phase, if alive. Only this diagnostic
   receives the switch timing.

## Scoring and checks

For each family and arm separately score the first 16 scheduled
choices in each phase, also the final eight of each such window.
Correct means gather on good food or rest on bad food under the
actual delivery rule. Count unexposed positions as misses. Include
fatal decisions, entry losses, all deaths and unfilled schedules.
Keep completed windows separate from survival. Report live decisions,
upkeep, activity costs, signed harvest and final minus initial energy
over all live ticks. Separately subtract one extra unit per live
decision from net energy as accounting sensitivity. This changes
neither the ledger nor survivors.

Predict the full rule's pooled net energy and its score in each
post-change window exceed both the additive and scrambled controls
within each family. Score ties as failed strict predictions. Separately
report a ten percentage point threshold and the final eight, plus
full-minus-control paired differences in all five comparisons. Do
not infer independent replication from polarities or repeated bodies.
The inverted control may improve performance through privileged timing.

Require both original CPU builds and exact agreement on archived
entry and prior frame, policy capture, census, fixtures and physical
steps. Reconstruct the one-bit lookup, scalar native scores, state
updates, timing, all balances and survival independently. Check
paired histories before exposure to different outcomes. Keep private
transcripts outside the checkout. Publish aggregate counts, paired
differences and reproducible digests only.
