# Why retaining one bit earned 4,653 extra energy units

This post hoc check uses the [frozen binary rule](../bit/selected.json),
[three-cue rules](../ternary/selected.json) and [existing transfer
ledger](../ternary/README.md). It counts cues in the original schedules
without rerunning a decision or selecting a new policy.

## What the bit means

Let c be 1 for a positive cue and 0 for negative. A state bit h=0
means gather on positive. A bit of 1 means gather on negative.
On either informative cue the selected policies gather when
**h XOR c** is 1. Let g be 1 if energy rose.

* While resting, h equals c and g is zero. The update keeps h.
* After a successful gather, h differs from c and g is one.
  Again the update keeps h.
* After an unsuccessful gather, h differs from c and g is zero.
  The update reverses h.

In all three cases **the next stored preference bit equals c XOR g**.
The preferred cue sign is its complement. This reconstructs the
controller's own next preference. It can still be wrong. For example,
in state zero it rests on a negative cue and pays one unit of upkeep
regardless of which sign pays. That observation cannot distinguish
the two possible external mappings.

## The cost of learning the preference again

Every one of the 384 paired phases contains both signs in its first
12 informative offers. A wrong preference must therefore cause a bad
gather and a correction before the pause. A correct preference stays
correct while the mapping holds. Across blanks the full rule preserves
that bit. The one-step rule sets it to zero. Clearing the full rule
before the next offer has the same effect on subsequent actions.

After each positive delay only the member of the pair where negative
pays has to recover. Each negative cue before the first positive is
a missed good gather. At the first positive the one-step rule makes
one bad gather, corrects and thereafter agrees with full. All phases
had a positive cue in the second half.

| Cost to the one-step rule | Count | Energy difference | Total |
|---|---:|---:|---:|
| Rest at −1 instead of gathering at +4 | 393 | 5 | 1,965 |
| Gather at −8 instead of resting at −1 | 384 | 7 | 2,688 |
| Total | 777 | | 4,653 |

By offer number after the pause the differing choices count 384,
204, 107, 48, 19, 9, 5 and 1, then zero. Thus 393 of the 777 extra
correct choices came **after** the first returning offer. The same
advantage holds at 1, 4, 12, 32 and 64 blanks because the offers are
identical and both rules pay the same upkeep. There is no difference
without a pause. This calculation assumes a fixed mapping through each
pause, reliable feedback and no death or cap. It is specific to the
ledger.

From repository root, `python3 -BS -m examples.research.duet.autopilot.lifetime.d2.costs.check`
checks all reachable table entries, schedule conditions and exact
differences in the saved results. Run the tests with
`python3 -BS -m unittest examples.research.duet.autopilot.lifetime.d2.costs.test_costs`.
