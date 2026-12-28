# A delayed response absent at entry returned in another family

The [83-update contrast](../README.md) for individual 216457 in one
historical CPU population was absent from both intact parents. None of
512 entry controllers showed the same delayed response on its recorded
inputs. **105 earlier births could reproduce it.** Of those, 104 had
exactly its unordered pair of sequences. Those earlier matches lay
outside both uninterrupted chains of strand donation.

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
