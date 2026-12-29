# Independent replay and limits on short histories

This is a post hoc check of the [voluntary trial](PLAN.md). It leaves the
trial criteria, samples, tapes and evolutionary runs intact.

## Did hidden information leak?

[scalar.py](scalar.py) reconstructs the cue sequences and computes every food
sign directly from the absolute block number. It reads six unfiltered occupied
draws, one from each discovery arm, and decodes each table independently.
Four constructed tables cover all initial guesses of the simple adaptive
tracker. Two additional tables force severe attrition by always resting or
always gathering, including on blanks. All five interventions on each table
and all 19 fixed and adaptive rivals ran on both schedules, both seeds and
all three change conditions. A temporary copy of the C++ driver recorded
each decision. The independent replays matched on pre-choice state,
action, actual gain flag, supplied rise and death for all 12,537,113
decisions. All tallies also matched the unmodified driver. The
[transcript digests](scalar.json) cover these specimens only.

A controller sees the cue and its state at choice. Physical payment follows
the choice. A surviving gather earns a rise only when its food pays, except
in the false-feedback arm, where the independent decoy sets the rise on
gathers. The decoy cannot change the payment for the action taken. It uses
a separate shuffle of 16 assignments, four of each initial sign and rule.
Each assignment is shared by the four real settings with identical cues.
One member of each quartet has an exact match to the decoy. The decoy
preserves temporal correlations. Each meal follows that assigned trajectory.

Without attrition, all four false-feedback actions must coincide at every
signed offer, with two correct. A cleared state likewise forces two hits at
each return. Truncating at death can only reduce those counts. The lethal
choice and payment count, and later scheduled opportunities score zero.
Thus a control can score far below half without systematic prediction of
the wrong answer. Each phase has 1,024 return opportunities per schedule
and its last eight gaps have 512. The ordinary gate requires at least 103
extra correct returns and 257 late hits in each of the last two phases
on both schedules, plus strictly more net energy per schedule than each
mandatory rival. The two adaptive families remain separate comparisons.

## What can the last two observations explain?

Consider any deterministic policy of the current cue and the last two
actual (cue, rise) pairs, including one that ignores some of those inputs.
It may also depend on time and any public information common to a quartet.
It gets no other private memory, past action bit, raw energy, or hidden
label. Both versions of the trial's recent-only reconstruction are in this
class. The stronger bound below also allows an arbitrary choice of how to
act on its input at each tick. Fixed rivals which remember a preference
from earlier than this window and adaptive trackers require separate tests.

At each gap the four worlds realize each possible combination of paying
sign before and after the gap exactly once. Divide the worlds into two
pairs by the preceding paying sign. Within each pair, the next correct
actions differ. At the return only the preceding block's last rise and
the blank's zero rise can distinguish them. Consider uninterrupted lives
first. We can extend a dead life hypothetically because its policy needs
no energy input. Removing any correct guesses after death never increases
the actual score.

* If the last signed cue was harmful, neither world can gain a rise,
  even when gathered. That pair scores at most one.
* In the pair where that last cue paid, actions can differ and determine
  whether a rise occurs. But these two worlds start identically at birth.
  At later blocks a harmful opening after a blank gives two zero rises.
  So do any consecutive harmful cues within the block. Each forces the
  two histories to coincide. From then on their cues and food quality
  match until the gap, so equal histories give equal actions and equal
  rises by induction. At the return this pair also scores at most one.
* Otherwise allow two correct in that second pair. This relaxes all
  consistency constraints between blocks. A quartet can score at most
  three and can exceed two only after the initial block, when first and
  last cues agree and no consecutive pair opposes that final cue.

On balanced blocks the exceptional case is impossible. A block starting
and ending with the paying cue must change within-pair orientation from
paying first to paying last somewhere, putting two harmful cues together.
The bound is therefore 512 per phase. On independent blocks it depends
on the realized cue order.

[short_bound.py](short_bound.py) checks this by a separate finite search.
It starts with every possible incoming rise assignment followed by the
common blank, or with identical empty histories at birth. At each signed
offer it propagates all 16 possible action maps of two prior rise bits
across the quartet. The map is shared by worlds with the same observations,
and only a gather on paying food writes a one. It maximizes over all final
actions on the remaining bit and checks both query signs. The local maxima
match the formula for all 340 strings of lengths 2, 4, 6 and 8 under
both starting conditions. The search also checks the actual crossing
of signs and recomputes every cap directly from the trial tapes.

### Stronger comparison on the original draws

In phases two and three the independent schedule allows at most 586 and
594 hits in discovery, and 598 and 607 in confirmation. Each count is
out of 1,024. The [full results](short_bound.json) include earlier phases
and late returns. All 399 discovery and 686 confirmation draws qualifying
under the original voluntary gate exceed the applicable upper bound on
both schedules in both scored phases. The smallest excess is 17 hits.

Requiring at least 103 hits beyond the bound on all four comparisons
in addition to the original gate leaves the following counts.

* In discovery, 159 of 512 assigned slow-change colonies and 85 of
  512 fixed-rule colonies with four states qualify. No other arm had
  qualified draws.
* In confirmation under slow change, 202 of 1,024 assigned colonies
  with duplicated founders and 62 of 1,024 with unrestricted founders
  qualify.

These counts keep empty colonies in the denominators and repeat a
genome when separately sampled from multiple colonies. This is a
descriptive test after seeing trial results. It bounds return accuracy
on these tapes. It gives no universal energy guarantee, no advantage
over the adaptive trackers and no mechanism for how longer history is
used.

## Does replay use unreachable transitions?

Yes. The recent arm reconstructs from birth using the last two factual
observations. Sometimes the reconstruction would have rested when the
actual individual gathered successfully. Replaying a rise there can read
a transition that the intact controller never uses. Thus changing a
normally invisible destination can move this comparator.

[recent_check.py](recent_check.py) replaces every rise destination for a
rest or a blank with the no-rise destination. It rechecks both schedules
of the main change condition across all 9,903 [discovery](recent_discovery.json)
and 11,555 [confirmation](recent_confirmation.json) table labels in the
trial. Original score digests match. Every other intervention and rival
is unchanged. Recent-only scores change on 7,094 and 7,126 discovery
tables and on 8,654 and 8,673 confirmation tables in balanced and
independent order. No gate outcome changes on either schedule in either
study, including the separately counted paired census. This sensitivity
check applies to that particular replacement. The bound above covers all
deterministic replacements within the same two-pair class on return hits.

## Replay from the repository root

Use Python and g++ with C++17 support. The unit tests include one native
panel and the entire local bound search. Full census sensitivity runs
take longer.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.trials
d=examples/research/duet/autopilot/lifetime/d2/colonies/shifts
python3 -BS -m unittest "$m.test_scalar"
python3 -BS -m "$m.scalar" | cmp - "$d/trials/scalar.json"
python3 -BS -m "$m.short_bound" | cmp - "$d/trials/short_bound.json"
python3 -BS -m "$m.recent_check" | cmp - "$d/trials/recent_discovery.json"
python3 -BS -m "$m.recent_check" --confirmation "$d/confirmation/ledger" --reference "$d/trials/confirmation.json" | cmp - "$d/trials/recent_confirmation.json"
```
