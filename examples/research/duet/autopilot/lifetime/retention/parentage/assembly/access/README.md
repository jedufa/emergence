# The first possible encounter produced the delayed response

[Plan](PLAN.md) · [Counts](results.json) · [Entry copies](ROOTS.md) ·
[Mechanism test](DIVERSITY.md) · [Profiles](diversity.json) ·
[Earlier reconstruction](../README.md)

In a selected population we previously found a controller using an old
internal balance at a birth. The ninth balance was 84. Replacing it by
78 kept 295 intervening actions unchanged and switched the last choice
from rest to gather. Here a match means a controller passes **both** of
those fixed action sequences from birth, including unique last winners.
The input history, external scores and outcome of the real birth are
held fixed. The recorded individual lived through the experience.
The other candidates were tested on its inputs.

## Inheritance had opposite effects on opportunity and probability

No earlier parental contact could have supplied the response through
whole strands. Our prediction of at least one such contact failed.
The very first possible one, the 2,643rd frozen birth at tick 58,550,
actually supplied it. Two of four labelled choices worked. The
parental controllers themselves could not follow the full path.

Changing the rule in a detached test opened **11 earlier contacts**,
starting 494 ticks sooner. At the original birth the match probability
fell from 1/2 to 1/8. At all six recorded matches the probability fell.
Two other observations help explain how both results can hold.

| Fixed contacts | Whole strands | Row exchange |
|---|---:|---:|
| Births examined | 43,746 | 43,746 |
| Births with a possible match | 14 | 25 |
| Distinct feasible parent pairs by identity | 9 | 16 |
| Distinct feasible parental controller pairs | 6 | 12 |
| Earliest feasible birth | 176011 | 174459 |
| Tick of earliest possible match | 58,550 | 58,056 |
| Distinct passing offspring controller pairs | 2 | 152 |
| Expected matches at the original 14 contacts | 5.750 | 2.352 |
| Expected matches at the 11 new contacts | 0 | 0.906 |
| Expected matches across all contacts | 5.750 | 3.258 |

* The exact focal pair was available at the same 13 contacts under
  either rule. Its expected count fell from 5.5 to 545/512. The 11
  additional opportunities all involve other combinations.
* At each contact, divide its successful labelled choices by the number
  of equally weighted choices **at that contact**. Sum those probabilities.
  The expected counts are 23/4 and 417/128. Dividing the 1,632 successful
  exchange masks by all 15,505,908 masks would weight some births more
  than others. These calculations fix the actual sequence of parents.
  A different child could change every later event.

Of 130,816 unordered pairs of different entry individuals, ignoring
location, 273 could have assembled a match. Their 322 compatible slot
pairs involved 46 living individuals. Only two compatible slot pairs
ever became jointly available to real parents through descendants.
[All six actual matches](ROOTS.md) descended from just one of these
pairs. The historical population used only whole strands.

## What varied and what stayed fixed

The 353 distinct passing unordered pairs across entry and the two
transmission tests include many different controller implementations.
In **every** one, row five alone changed the final rest versus gather
margin. Removing its score change from all seven final scores eliminated
the altered gather. Our prediction of different contributing rows
failed. This tests immediate readout. It does not imply that row five
alone stored the old input throughout the delay.

| Possible combinations | Pairs | Recurrence arrays | Centered score paths | Response profiles |
|---|---:|---:|---:|---:|
| Different entry individuals | 203 | 4 | 99 | 3 |
| Whole strands at actual contacts | 2 | 2 | 2 | 2 |
| Row exchange at actual contacts | 152 | 5 | 126 | 2 |
| Only the 11 earlier contacts under exchange | 73 | 2 | 47 | 2 |

The sets overlap. A profile counts which of 33 replacements for the
ninth balance, from 64 through 96, left all earlier actions intact
and triggered a strict gather at choice 305. The recorded pair gave
70–78 inclusive. Among row combinations 70 pairs gave that profile
and 82 gave 71–79. Among potential entry pairings, 21 gave 70–78,
168 gave 71–79 and 14 gave **73–83**. Thus a change from 84 to 83
worked for 14 potential combinations, although it failed in the
recorded parent. Neither transmission rule could supply those 14 at
any actual contact. Both predictions of variation in profiles passed.

## Scope and verification

One recurrent archive, chosen for a rare result, supplies every contact.
These are conditional tests on the old inputs. They cannot say how the
new controllers would behave in their own bodies or whether selection
favored the response. The GPU measurements use a different controller.
They test population survival separately.

Reuse the private work directory from the [two historical recordings](../README.md#reproduction-and-limits).
The diversity command also runs the complete contact enumeration.
All reported hits pass a separate dense reconstruction. The sparse
reader checks the first disagreement of every original entry and frozen
child against both historical builds.

```sh
m=examples.research.duet.autopilot.lifetime.retention.parentage.assembly.access
python3 -BS -m unittest "$m.test_access" "$m.test_roots" "$m.test_diversity"
python3 -BS -m "$m.diversity" --work "$work"
python3 -BS -m "$m.roots" --work "$work"
```
