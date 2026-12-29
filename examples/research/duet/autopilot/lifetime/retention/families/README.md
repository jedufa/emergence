# A delayed response absent at entry reappeared outside both donor chains

The [83-update contrast](../README.md) for individual 216457 in one
historical CPU population was absent from both intact parents. None of
512 entry controllers showed the same delayed response on its recorded
inputs. **105 earlier births could reproduce it.** Of those, 104 had
exactly its unordered pair of sequences. Those earlier matches lay
outside both uninterrupted chains of strand donation. This does
not rule out shared genealogy through other paths.

The [plan](PLAN.md) separated reproduction of the ordinary path from
expression of the delayed response. In the latter test we substitute
a different controller, start it twice from a cold state and alter one
private reading in one copy. Both copies must choose the same actions
as each other until the target. At the target both winners must be
unique and have the same ordering as the original observation. The
ordinary test also requires agreement with the child. Joint means both.

| Child and control pool | Controllers | Ordinary through target | Same first response | Joint |
| --- | ---: | ---: | ---: | ---: |
| 216255, both parents | 2 | 2 | 2 | 2 |
| 216255, at entry | 512 | 12 | 28 | 12 |
| 216255, earlier births | 42,886 | 3,484 | 4,295 | 3,484 |
| 216457, both parents | 2 | 0 | 0 | 0 |
| 216457, at entry | 512 | 1 | 0 | 0 |
| 216457, earlier births | 43,088 | 105 | 105 | 105 |

**Both open predictions failed.** Neither parent of 216457 showed the
same response even when allowed to take its own ordinary actions. The
one entry controller that matched through choice 87 failed the response
test. One parent first departed at choice 4 and the other at choice 47.
Neither showed any difference between its two copies through 87. Two
of the four possible physical donations reproduced both paths. The
first earlier joint match was 176262. No match occurred in the 90
or 88 prior carriers along the two physical lines.

In contrast the 137-update response of 216255 was shared by both
parents and all four possible donations. One line matched without
interruption across 19 consecutive transmissions and the other across
one. At entry, 9 of 484 distinct pairs already met both tests.

All 1,180 distinct controller comparisons per case were computed with
both dense and sparse recurrence code. [Paths](paths.csv) preserve
physical locations and overlaps. [Counts](results.json) include
separate distinct-pair and birth denominators. These are imposed
replays of the child's ordinary score and energy history. Even an
exact match cannot show what an ancestor actually experienced or
whether a response improved performance.

From the repository root run

```sh
m=examples.research.duet.autopilot.lifetime.retention.families
python3 -BS -m unittest "$m.test_families"
```

The test reconstructs both tables and verifies every byte.

## The response was assembled repeatedly from pre-existing parts

In [the follow-up](RETURN.md) we included the focal birth and all
43,088 earlier births after mutation stopped. For every birth we
tested its intact parents and all four ordered donations on the
same 216457 path. There were 1,599 distinct unordered sequence pairs
to check, including the unrealized alternatives. The two replays agreed.

| Parents already matching | Births | At least one donation could match | Observed matches | Equal-probability expectation |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 42,911 | 129 | 54 | 56 |
| 1 | 153 | 137 | 42 | 53.75 |
| 2 | 25 | 25 | 10 | 12.5 |
| Total | 43,089 | 291 | 106 | 122.25 |

**54 of 106 matching births had no matching parent.** In 13 of
those births every possible donation would have worked. All four
donations could also fail despite a matching parent. That happened
at 16 parental pairings. Each expectation sums the fraction of the
four options that matched at the observed parental pairing. The
expectations hold the pedigree fixed, so the gap from the observed
counts has no independent-trials or selection interpretation.

The earliest reconstruction was 176262 and the latest was the focal
child. The two physical strands in that child originated at entry in
individuals 172766 and 172345. Neither intact controller expressed
the joint response. Two of their four possible combinations already
could. This is a new pairing of existing parts relative to the intact
entry population. Mutation during the freeze was unnecessary.
[Results](rebuild.json) include every match, the exposure table, the
blocks and all 16 update and readout combinations.

## How a private reading reached the rest action

Call parent 215395 the left parent and 216407 the right parent.
The right parent retained the reading in its fourth row. At choice 87
the two fourth-row values were −89 and −73. Both were negative, so
they cast identical votes. The left parent had a fifth row that read
the previous fourth row minus the current balance, but lacked the
same long-lived signal. Its own fifth row ended at −55 in both copies.

The child had the right parent's first four update rules, the left
parent's fifth row and a combined motor readout. Going into choice
86 the child's fourth row held 35 in one copy and 19 in the other.
Both private updates then read 23. The fifth row used the previous
fourth row, giving **35 − 23 = 12** and **19 − 23 = −4** for choice 87.
The signs now differed. The score for gathering stayed
at 308 while the score for resting moved from 168 to 360.

The [component test](BLOCKS.md) found the following.

* Of four hybrid tests with the child's motor weights, only the right
  update rules plus the left fifth row reproduced both action histories. Simply adding the
  fifth row to the intact right controller or to the other possible
  donation did not suffice. The other motor weights also matter.
* Silencing the fourth row's output still left the switch. Silencing
  that row's update erased it. The signal travels through the fourth
  row even though that row need not vote directly.
* At choice 87, exchanging the fifth private value alone transferred
  the winner in both directions. Exchanging any other single value
  failed. Of all 128 subsets of the seven motor outputs, exactly the
  64 that received the changed contribution to **rest** transferred
  the winner, in each direction. Changing the rest contribution alone
  sufficed in this context.

These are post hoc component interventions on a selected recording.
A possible response can reappear when its parts come together without
any new mutation. We have no evidence here of a survival advantage
or of a learned association. [Component results](components.json)
record the masks, scores, common histories' first departures and states.

```sh
m=examples.research.duet.autopilot.lifetime.retention.families
python3 -BS -m unittest "$m.test_rebuild"
python3 -BS -m "$m.components"
```

See [the reproduction comparison](DESCENT_RESULTS.md) for what happened
to observed births carrying this response, including the narrower
check with actual siblings of the same controller width.
