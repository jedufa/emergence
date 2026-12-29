# Does an extra memory bit let evolution cross the even-gap limit?

This is a new D2 and D3 experiment after the [gap test](../change/PLAN.md).
In that model, one bit can reverse a preference on every blank.
Under an even number of blanks this restores the original preference.
More generally, on two states a deterministic blank update is constant,
the identity or a toggle. Two applications are constant or the identity.
A one-time reversal that works after both two and four blanks, from
either preference, needs another mechanism. This bound requires rest
on blanks, no clock and no other private variable.

## Fresh paired trial

Use IDs 4000000 through 4000511, independent of all earlier starts.
Keep the original randomly drawn 256 founders and birth rules, the
occasional spontaneous sign change and the two-or-four-blank world
where the mapping reverses once per gap. After the same 18-bit draw,
duplicate both rows. All four-state transition targets initially point
into the first two states. A genome has 12 action bits and 24 two-bit
updates. Actions must remain linear thresholds per row. Every birth
has probability 1/4 of one uniform bit proposal, rejecting invalid
action rows. Compare using both bits with a paired inactive control
that masks the high state bit after each update. Both carry the same
genome and edit opportunities. No extra storage charge in either.
No planted adaptive policy, tournament, task score or intervention
on reproduction. Run to 65,536 ticks or extinction and retain
checkpoints at 4,096 and 16,384. Keep all losses. One uniform draw
per occupied pool at each checkpoint on separate random streams.

## Predictions and scope

The target policy can start with either preference, gathers only
the preferred sign and switches only after harmful intake while
food is present. It rests during every blank and reverses the
preference ONCE over each complete gap. Compare exact actions on
all possible signed histories with intervening gaps of length two
or four, including consecutive food offers. A gap requires an
intervening signed offer before another gap. Check all residents
at the three checkpoints, separately from the uniform draw.
Freeze these tests before running.

Predict at least one active endpoint draw implements the target
at 65,536 ticks, and more births in the active arm in more pools
than the reverse by that time. A draw can miss a rare carrier.
No inactive match is possible under the stated assumptions.
Record paired differences, prevalence across all assigned pools,
and direction of changes at the earlier checkpoints. For every
hit test transfer to previously unseen gaps of 1, 3 and 5 blanks.
A separately constructed solution and its masked copy are instrument
tests only. Report related behaviors separately if the strict screen
fails. No assertion about production W32 mutation rates or D4.
