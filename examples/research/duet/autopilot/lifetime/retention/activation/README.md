# When the fifth row changed a decision

28 December 2026 · [Roadmap D2 and D5](../../../../../../../ROADMAP.md#start-here) ·
[Plan](PLAN.md) · [Natural histories and age controls](HISTORIES.md)

In a single archived population, **99 of 108 carriers** made a decision
whose unique winner depended on the fifth row's contribution to rest.
Nine such decisions occurred on ticks when eight carriers actually
became parents or had another child. Removing that contribution would
switch each of those decisions from rest to gather. Both parents had to
rest during this part of the run.

That does not tell us how far back the decisive information went. The
[original example](../README.md) required changing a private reading.
Its exact 83-update delay **failed to recur on any other carrier's own
tape**. With the broader reading changes fixed in the plan, six other
carriers did show delays of at least 83 common updates. All six had
already reproduced by their first such decision.

## Which lives were observed?

A carrier must reproduce both recorded and altered choices of 216457
through choice 87, including the strict gather-to-rest change. Two
scalar implementations screened all 43,746 births after mutations
stopped. Of 108 carriers, 107 had the same unordered controller strands
as 216457. Two carriers were born after it.

We recovered every decision of these 108 and 184 other births in the
[original comparison](../families/DESCENT_RESULTS.md). All 292 acted.
We observed 47,425 decisions, of which 17,381 belonged to carriers.
Among carriers, 104 died and four remained alive when recording ended.
A fatal action still counts. It supplies no further private reading.

Of 108 carriers, 91 reached choice 87. Another 15 died earlier and two
were still too young. Among the 52 observed parents, 30 had a first
child **before** choice 87 and subsequently reached it, 18 after it,
none on it and four never reached it.

## Direct contribution to actual choices

A strict change requires different unique winners over all seven scores.
We removed one contribution on one factual decision at a time, keeping
every other score and state fixed. No alternative entered the world.
The following times compare each person's first strict change with
their first observed child.

| Intervention | Changed decisions | People | Before | Same tick | After | No child | Parents without a change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Remove row five at rest | 612 | 99 | 37 | 2 | 11 | 49 | 2 |
| Remove row five at all actions | 636 | 99 | 37 | 2 | 11 | 49 | 2 |

The 37 include 36 carriers besides 216457. Of 612 changes, 579 took
rest away and 33 introduced it. Four occurred on fatal decisions.
Among the 206 direct child events of carriers, 185 followed the parent's
first pivotal rest contribution, two coincided, 17 came earlier and two
had a parent with none. A child of two carriers counts for each parent.

A pivotal rest contribution was also common among controls. The table
uses the next 1,024 births per individual and the original matching
groups. The rates below are raw counts. Matching retained equal child
width and the same parental controllers.

| Group | People | Choices | People with change | Changed choices | On a birth tick | People with delayed change ≥83 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed opportunity, carriers | 91 | 13,827 | 85 | 497 | 7 | 3 |
| Mixed opportunity, others | 184 | 27,874 | 59 | 654 | 5 | 0 |
| Matched carriers | 48 | 7,783 | 45 | 262 | 5 | 1 |
| Matched others | 57 | 8,498 | 52 | 594 | 5 | 0 |

## Delayed responses to changed readings

The first probe lowered the private reading after choice three by
eight. All 91 carriers reaching choice 87 qualified. The first changed
winner came earlier in 68, never came through 87 in 22, and came at 87
only in 216457. It had its first child at choice 163. On choice 87
removing the fifth rest contribution would add 96 to rest and still
leave gather ahead by 44. Reversing its sign adds 192, putting rest
ahead by 52. This illustrates why the two tests differ.

For the second probe we gave the earlier update the next actual reading
whenever two consecutive positive readings differed. The next reading
is future information supplied by the investigator. We stopped at
the first different winner, identical states or the end. Every unchanged
copy agreed. Among 3,940 edits on carriers, 3,523 changed a winner and
417 ended without a change. All changes were strict. There were 3,816
edits with enough recorded choices for a gap of six, and 2,225 for 83.

| Common updates before change | Edits | Distinct decisions | Individuals | Gather to rest | Two-way transfer by fifth rest contribution alone |
| --- | ---: | ---: | ---: | ---: | ---: |
| At least 6 | 34 | 15 | 12 | 24 | 32 |
| At least 83 | 19 | 10 | 7 | 14 | 19 |

Of the 12 individuals, only 216457 showed the delayed change before
its first child. Seven showed it afterward and four had no observed
children. No delayed change coincided with reproduction. Among the
six other carriers with delays of at least 83, two had ten further
child events between them. The 184 other individuals supplied 6,684
edits, one strict change after six updates and none after 83.

### A decision 214 updates later

In 210794 the reading after choice 72 was 50. Substituting 42 first
changed scores at choice 74. Winners agreed through choice 286. On
choice 287 row four was −261 versus −277, but row five was −3 versus
+13. Rest won by 155 on the actual path and gather by 37 with the
altered reading. The last of its seven children arrived **one tick
before** this decision. The [complete prefix](longest.csv) reproduces
the two trajectories from a zero start by the independent
[closed form](../MECHANISM.md).

All timing is descriptive. These related individuals share a selected
history. The study measures action dependence. It cannot establish a
benefit to offspring counts or learning. The historical CPU controller
has a feedback link absent from the [GPU model](../../../../experience/erg_memory/horizon/README.md).

## Reproduce

Run the fast tests at the repository root. They recount the tables,
reconstruct the longest example, and check the recorded history pairs.

```sh
m=examples.research.duet.autopilot.lifetime.retention.activation
python3 -BS -m unittest "$m.test_activation" "$m.test_prefix"
```

For the full check, use a temporary directory outside the checkout.
The observer replays only seed 2937091394. Both disposable builds must
match all prior frame hashes, the ordered births, transmitted strands,
and all earlier endpoint choices and comparison results. They must
also agree byte for byte on the additional observations. Every observed
state, update and score is checked in scalar replay.

```sh
work=$(mktemp -d)
python3 -BS -m "$m.native" --work "$work"
python3 -BS -m "$m.run" --work "$work"
python3 -BS -m "$m.prefix" --work "$work"
```

[Members](members.csv) give birth ticks and children as ID@tick.
Tick labels are the clock **after** the transition. Choice one ends
one tick after birth. The shorter window counts decisions through the
tick of the 1,024th subsequent birth and children through that exact
birth ID. [Pivots](pivots.csv) and [delays](delays.csv) use action 0 for
rest and 5 for gather. The timing columns in [timing.csv](timing.csv)
compare the first event with the first child. Columns beginning with
`children_` compare each child with that first event. `events_at_birth`
counts distinct decisions on a parent tick, including later events.
[Summary](summary.json) includes the plan and recording hashes.
