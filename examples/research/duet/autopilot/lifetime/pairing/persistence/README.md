# How long did a matching controller persist on the donated strands?

**Four of the eleven endpoint individuals had a continuous match through
at least two transmissions. Nine had a match reappear after a break.**
Those groups overlap. A count of all earlier occurrences can therefore
overstate how long a pairing stayed together.

The [previous comparison](../README.md) found seven cases with an
immediate match among the eleven histories that no entry controller
could reproduce. Here each of the eleven has two paths. We follow the
actual strand received from each parent and then that same copy back
through its donors, stopping at the mutation freeze. These paths span
88 to 116 parent-to-child transmissions. They can share ancestors.

Two separate criteria gave the same terminal run lengths on all 22
paths. One requires the same unordered pair of strand sequences. The
other asks whether a carrier's intact controller, from zero state, can
reproduce the endpoint member's choices on the **endpoint member's
inputs**. This measures a capacity under fixed conditions. It does not
show how the earlier carrier acted in its own body. Only one strand is
tracked along a path. Its partner can be replaced by an identical
sequence from the other parent.

## All eleven cases

Each slash separates the two transmitted sides. The cutoff is the first
choice by which every intact entry alternative had disagreed. Terminal
length counts consecutive matching transmissions back from the endpoint.
An endpoint with a different immediate parent on a side has length zero
on that side. The last column counts distinct runs of choice matches,
including the endpoint itself.

| UID | Choices | Cutoff | Path lengths | Terminal lengths | Matching runs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 215917 | 392 | 381 | 92 / 100 | 3 / 0 | 8 / 11 |
| 216026 | 357 | 184 | 93 / 103 | 4 / 0 | 8 / 12 |
| 216221 | 293 | 235 | 101 / 92 | 0 / 3 | 13 / 8 |
| 216297 | 269 | 19 | 96 / 97 | 1 / 0 | 18 / 19 |
| 216441 | 223 | 112 | 90 / 90 | 0 / 0 | 1 / 1 |
| 216457 | 217 | 89 | 90 / 88 | 0 / 0 | 1 / 1 |
| 216470 | 213 | 169 | 94 / 114 | 0 / 0 | 5 / 13 |
| 216473 | 213 | 160 | 92 / 105 | 8 / 3 | 6 / 6 |
| 216555 | 188 | 55 | 90 / 93 | 0 / 0 | 14 / 14 |
| 216560 | 186 | 84 | 90 / 95 | 1 / 1 | 2 / 5 |
| 216681 | 150 | 115 | 116 / 96 | 1 / 0 | 13 / 5 |

Taking the longer terminal run for each member gave a median of one
transmission and a maximum of eight. For UID 216473 the first side
traces continuously through eight transfers back to carrier 213230.
The nearest earlier match after the break was 17 transfers back.
Its second side has three continuous transfers and a separated match
33 transfers back. That same endpoint member had an [immediate loss of
six energy units](../../inheritance/PAYOFF.md) against the entry
alternative on choice 160. Neither measurement determines fitness.

The two criteria diverge farther back. Side zero of 216470 and side
one of 216681 each have five runs of matching choices and four runs
of matching pairs. Two members, 216441 and 216457, had no match
before the endpoint along either transmitted strand. Other paths,
individuals and the period before the switch remain outside this test.

## Verification and limits

The [plan](PLAN.md) fixes the selected histories and two criteria.
[Recount](run.py) checks the primary tables, replays choices with two
calculations, and compares backward tracing with forward propagation.
In [paths.csv](paths.csv), copies are listed from endpoint to entry as
twice the carrier UID plus its side. The two flag strings are in that
order. A one is a match. Read them as text to preserve their full length.
The earlier column is the distance back to the nearest match beyond a
break, or zero if none. The [report](results.json) pins the table,
including every matching flag.

All 11 were chosen by the earlier entry comparison in one selected CPU
world. The shortest history in this set lasted 150 choices. At least one
entry alternative still matched each of these histories at choice 16.
Shorter histories had fewer opportunities to qualify. These data cannot
estimate the frequency of persistence across populations, the effect of
an inheritance intervention or cumulative adaptation.

```sh
python3 -BS -m examples.research.duet.autopilot.lifetime.pairing.persistence.run
python3 -BS -m unittest examples.research.duet.autopilot.lifetime.pairing.persistence.test_persistence
```
