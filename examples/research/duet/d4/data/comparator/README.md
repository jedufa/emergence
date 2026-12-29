# A population evolved a way to use the last meal

**One selected W32 population, 1141044428.** Its organisms started with
no private rows. During evolution, a two-row circuit spread that could
compare successive energy readings. A rise favored gathering again.
Removing the direct contribution of that comparison to decisions led to
extinction at both tested map positions. Preserving it as the only private
contribution sustained the population in both.

This is a causal result for one evolved population in the tested ecology.
The two map positions share their development. A second CPU build
reproduces the same history. Neither provides an independent origin.
A short inherited response can explain the result without learning.

## Why repeating a meal can pay

Every eight ticks the world advances hidden quality ranks around a ring.
A good meal is evidence about the next meal at the same site, especially
before the next change. No sensor reports the rank. The controller reads
energy after every tick, including the costs of eating, movement, mating
and private processing. We found this case by following the sole intact
survivor of seven [rapidly changing scattered landscapes](../discovery/exceptions/README.md).
The [step-by-step controls](../discovery/feedback/README.md) led to
the [specific intervention plan](../../COMPARATOR.md).

At a sampled decision within an unchanged eight-tick block after good
food, removing only the intake term from the last private reading often
changed gathering into resting. Across both map positions, **62,696**
such decisions occurred on safe sites and none on harmful sites.
At a change boundary, 3,284 of 8,974 corresponding gathers were harmful.
The response can outlive its usefulness. [Full local accounting](../discovery/meals/README.md)
compares the two actions at the same physical state.

## How the circuit works

In [the first affected individual](carrier.json), UID 173268, the first
private row stores the negative of the current energy reading. The next
row adds the current reading to the previous first row. Within the native
range this computes the difference. It is the sign of that difference
that enters the private motor scores. There are also three other rows.

| Reading at the first changed decision | Actual | Remove only the food gain |
| --- | ---: | ---: |
| Previous energy | 109 | 109 |
| Latest private reading | 115 | 108 |
| Second row | +6 | −1 |
| Private contribution to gather | 864 | 96 |
| Private contribution to rest | −384 | 384 |
| Winning action including ordinary features | Gather | Rest |

The actual balance stayed at 115 for both decisions. The intervention
removed the seven-unit intake term from the private update at scoring.
The one-unit cost remained. Both signs of the same two-row computation
were counted if increasing energy favored gathering over resting.
The native ±1,023 saturation limits the exact subtraction at extreme
values. Other network structures could implement a similar response.

## How it spread

| Development tick | Living | Any private rows | Matching directional comparison |
| ---: | ---: | ---: | ---: |
| 0 | 256 | 0 | 0 |
| 12,000 | 512 | 348 | 0 |
| 14,400 | 512 | 339 | 36 |
| 24,000 | 512 | 445 | 151 |
| 36,000 | 512 | 493 | 360 |
| 45,600 | 512 | 489 | 404 |
| 57,600 | 512 | 483 | 317 |

[All 25 censuses](development.csv) show the first sampled occurrence at
14,400. The exact first mutation is unknown. The comparison appeared in
317 of 512 organisms at challenge entry. Among [55 discovery entrants](discovery.csv)
across all geometry conditions, only this population had the directional
form at entry. Across the other 54 entries, 33 actors had a subtractor without this
directional preference. Four were in the same rotating scattered condition. A [pilot counterexample](pilot.csv), 1130280209,
had 25 of 512 carriers and still died. Presence alone did not guarantee
persistence. The census targets the first two rows and the specified
motor contrast, so it cannot exclude other forms of feedback.

## Which contribution was needed?

Each copy starts at the same challenge entry. The shifted placement
translates the entire future quality field by 16 columns. It leaves the
physical population and existing food stock in place.

| Private motor output at each decision | Original placement | Shifted placement |
| --- | ---: | ---: |
| Intact | 493 alive | 512 alive |
| Omit the latest positive intake in every row | Extinct at 816 | Extinct at 1,027 |
| Omit that intake only in the comparison row of carriers | Extinct at 734 | Extinct at 1,017 |
| Omit it everywhere except that row | 512 alive | 455 alive |
| Silence the comparison row in carriers | Extinct at 969 | Extinct at 1,174 |
| Retain only that row in carriers, no private output in other actors | 512 alive | 512 alive |

All survivors reached 14,400 challenge ticks. All copies
preserved ordinary observations, physical effects, actual private
updates, inherited motor weights, width fees and sexual reproduction.
Mutation was frozen during challenge. Removing a direct motor contribution
leaves any indirect effects on other rows intact. These tests identify
a dependence under these interventions. They do not show that one row
can sustain a body without the native controller or social context.

## Reproduction and limits

[Full counters and frame hashes](interventions.csv) · [Audit](audit.json) ·
[Build receipt](receipt.json) · [Native driver](../../comparator.cpp) ·
[Independent Python circuit calculation](../../comparator.py) ·
[Replay steps](../../REPLAY.md)

Two CPU builds agreed exactly on all censuses, interventions and final
frame hashes. Intact replay and the global positive-intake omission
also reproduced the earlier experiment. The Python reader independently
verified the circuit against every live entry vector in the geometry
panel and reconstructed all seven private motor contributions for the
example. The two-row rule was identified after selecting a survivor.
Replicate prospectively before estimating prevalence or claiming a
general evolutionary effect.
