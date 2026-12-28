# Two inherited changes mattered 284 decisions before the delayed response

[Roadmap D5](../../../../../../../../ROADMAP.md#start-here) ·
[Search plan](PLAN.md) · [Reversion plan](REVERSIONS.md) ·
[Parent decision](../witness/PLAN.md) · [Counts](summary.json)

Actor 176011 carried two strands that together allowed its actual
choices through a [birth at decision 305](../parents.csv). One earlier
private reading could change that decision. The two parents' intact
controllers each failed to produce the same history on those inputs.
One departed at choice 10, the other at 60.

We traced both strands through 356 and 349 donations respectively.
Each carried a historical change of one unit in a weight for gathering.
Undoing either change alone switched a much earlier decision, choice
21, from resting to gathering. The hidden values remained identical
at every step when we supplied the same input sequence. The mutations
helped determine which actions were taken on the way to the delayed
response. They did not create its stored information.

The [five-site follow-up](ROLES.md) traces the earlier changes that
separated storage, recall and the action sequence.

## Two tests of the same controller

The first test requires the complete action prefix and both strict
terminal choices. On the second test we keep supplying the recorded
readings even after an alternative would have acted differently.
From that point on, the result describes the controller on a fixed
input sequence. The alternative body may never have reached that state.

| Historical weight restored | First wrong factual choice | Rest / gather scores at choice 21 | First different choice between input versions with forced readings |
|---|---:|---:|---:|
| Neither | None | 39 / −19 | 305 |
| Earlier weight on row two | 21 | 39 / 77 | 305 |
| Earlier weight on row three | 21 | 39 / 77 | 305 |
| Both | 19 | 39 / 173 | 305 |

At choice 305, **all four** versions score rest 363 and gather 195.
After substituting the ninth reading they score rest 171 and gather
195. The prediction that at least one reversal would remove this
terminal response failed. Each individual change was necessary for
the observed earlier action sequence in the final pair. The combined
reversion failed even earlier than either individual change.

## Where the combination came from

* At tick 56,104, birth 168842 changed the row-two gather coefficient
  at zero-based address 17 from +1 to +2. At 56,847, birth 171060
  changed the row-three coefficient at address 29 from −2 to −1.
  Neither event changed width. Along each path only one transition
  switched the joint test on when paired with its final partner. The
  same two paths share a physical copy as recently as individual
  156341, side one in zero-based indexing.
* At tick 57,600, seven living individuals carried a descendant copy
  of the change at 29 and ten carried a copy of the change at 17.
  No one carried both. The two exact final sequences occurred in one
  and three living individuals respectively. None of the 512 entry
  controllers passed. No new controller mutations occurred afterward.
* At tick 58,550, parents 175831 and 175923 each contributed one
  strand. Two of four labelled possibilities passed, representing the
  same pair because the latter parent had two identical strands.
  Either final strand alone failed on choice 18. Across the two
  ancestral version paths, only 16 of 18,432 pairings passed. Versions
  are successive changes, so some sequences can recur. These are
  exhaustive combinations on those paths, not a population frequency.
* There were seven joint hits among the 256 initial actors and
  216,858 subsequent births. An earlier developmental actor, 172182
  born at tick 57,198, passed with **different** recurrence, motor
  weights, state trajectories and scores. It carried the change at
  29 by descent but not the change at 17. This makes the necessity
  claim specific to the final pair. No earlier frozen birth passed,
  contrary to prediction. The six frozen matches, starting with
  176011, all used the same unordered pair.
* Two of those matches, 176068 and 176236, were children of 176011
  born **before** its decision 305. Their ability to reproduce the
  response on this tape says nothing about whether they encountered
  those inputs. The child at decision 305, 176961, did not match.

## Reproduction and limits

Only aggregates and verification digests are retained here. The
private reconstruction tests every successive physical donation
and every combination of ancestral versions. The
replay checks six-row clipping, simultaneous updates and the native
tie rule. Both terminal winners must be unique. Two historical builds
agreed on all 217,114 records. A sparse scalar implementation rechecked
each hit, all entry individuals and both parents. A separate dense
implementation agreed on both score and state sequences for all four
[reversions](reversions.json) and the earlier developmental case.

From the repository root, create a new empty private directory outside the checkout.
Use the archived toolchain described in the [parent study](../PLAN.md).

```sh
work=$(mktemp -d)
m=examples.research.duet.autopilot.lifetime.retention.parentage
python3 -BS -m "$m.witness.native" --work "$work"
m="$m.assembly"
python3 -BS -m "$m.native" --work "$work"
python3 -BS -m "$m.run" --work "$work"
python3 -BS -m "$m.reverse" --work "$work"
python3 -BS -m unittest "$m.test_assembly"
```

All assignments, families and histories above concern one selected
digital population and one selected input sequence. We can identify
historical changes that let the controller reproduce a particular
behavior. We cannot conclude that selection favored those changes
for this effect, or that the delayed behavior enhanced lifetime fitness.
