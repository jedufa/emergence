# A silent input hid an energy comparison

This [exploratory follow-up](../../exceptional.md) selected one success
after [permuted pressure](../pressure/b04/challenges.csv). It explains
an apparent exception to the earlier [structural screen](../../expansion/GENERALIZE.md).
The screen itself and its published counts remain unchanged.

At 57,600 ticks the selected population had 512 individuals. The old
screen recognized 32 with a directional comparison. Ignoring incoming
edges from rows that cannot receive energy revealed 116 more. The two
groups did not overlap at entry. Neither class was present at entry under
the other two histories of the same founder. In the permuted history
the first positive [census](development.csv) for the additional class
was at tick 47,360. The first mutation could have occurred earlier.

## What the apparent exception computes

All 485 intact survivors at the original rate and placement passed the
additional screen. None passed the original one. Their first private
row never receives input, so it remains zero. Their second stores
negative energy. The third receives negative energy, subtracts the old
second row and adds the old first row. That last edge excluded it from
the original screen. The result is previous minus current energy, with a
negative gather-minus-rest weight. The [motor readout](../../../experience/growth/genome.hpp)
uses the sign of the state. Increases favor gathering over rest.
This score contribution need not determine the action.

The sign calculation allows clipping, and uses zero for missing early
readings. On the original intact path no comparison needed clipping.
There was no isolated alternating signal of the kind found in the
[other selected origin](../alternation/README.md) at this endpoint.

## Which inputs mattered?

Each cell is a final population after 14,400 challenge ticks or zero at
extinction. Both placements use the same intact entry with rate eight.
The shift changes only the hidden quality addresses by 16 columns.
Classify each newborn by its own expressed rows. Change only private
motor contributions. All states, including outgoing links from silenced
rows, continue updating normally. Charge for the full width. The sham
replays up to seven observations from their factual starting state.
The short histories start from zero.
All 38 copies at rate sixteen died. [All 76 copies](copies.csv) include
the unsuccessful interventions, first changed action and exposure.

| Private score intervention | Original | Shifted |
|---|---:|---:|
| Intact or sham | 485 | 500 |
| Latest only | 0 | 0 |
| Last two readings | 512 | 512 |
| Last three | 0 | 459 |
| Last six | 475 | 489 |
| Latest for entry individuals only | 0 | 0 |
| Latest for descendants only | 0 | 0 |
| Silence original comparison rows | 0 | 498 |
| Silence masked rows | 0 | 0 |
| Retain only masked rows | 441 | 383 |
| Retain only both classes together | 448 | 0 |
| Latest on masked rows only | 495 | 512 |
| Latest on both classes | 0 | 0 |
| Latest everywhere else | 482 | 432 |
| Remove gain at the most recent reading on both classes | 0 | 0 |
| Remove loss there | 485 | 500 |

Silencing a row and removing its history gave different answers.
With only the masked rows restricted to the newest reading, all 495
and 512 survivors carried **original** comparison rows. When the same
restriction covered both classes, both copies died. Keeping only the
masked rows worked in both placements, yet retaining the union failed
in the shifted one. Simple monotonic accounts of adding information or
competing readouts fail here. Removing the loss term reached 183,546
eligible decisions on the original intact path without changing a score.
A smaller decline can preserve the sign used by the motor readout.
That control cannot measure benefit from an effective perturbation.

## Inheritance

The [intact censuses](lineage.csv) count both private strand copies per
individual. At tick 512 of the challenge no original individual remained
in either placement. The unshifted population fell as low as 87 at tick
457. The 970 private copies at its endpoint descended from three entry
strand copies, all in masked carriers. In the shifted placement all
1,000 descended from two, also in masked carriers. Although the original
carrier class left no private copies at either endpoint, silencing its
readouts from entry killed the unshifted population. Temporary
contributions and the eventual source of private strands can differ.

Independent sequence checks give the same result. All surviving private
sequences in both intact copies occur **only** in masked carriers at entry.
After truncating masked targets alone, all surviving sequences in both
placements occur **only** in the original comparator carriers at entry.
Many survivors held new combinations of existing sequences. In the
intact copies, 456 of 485 and 500 of 500 held a pair absent at entry.
These sequence checks were added after seeing the first build.

These are private chromosomes only. Other inherited traits, ordinary
policy weights, spatial assortment and competition can change too.
Reproduction continues during challenge with mutation frozen. This
study cannot establish individual learning, frequency across origins,
or a causal effect of developmental order.

## Verification

The replay checks all 16 parent rows, including the fixed and ordered
failures. Two serial builds independently reproduce the permuted
development and run every test. They must match on native outputs,
entry and terminal hashes and prior histories. Python checks the
encoded strands and reconstructs the screen by pruning unresponsive
sources. The signed difference is checked natively at every challenge
decision and again in the decoded living endpoints.

In the tables, `wide` means the original directional screen, `masked`
counts additional targets and `both` counts controllers with both.
`first` is the zero-based challenge decision tick or −1. Population
censuses count completed ticks. A changed score vector need not alter
the winning action. `newborns` counts decisions at age zero.
`origins` counts surviving entry strand copies by transmission,
including empty strands. A descriptive check added after observing
the first build counts distinct private `sequences` and unordered `pairs`.
`new_pairs` counts individuals whose pair was absent at entry. The
`_min` and `_max` columns bound possible source counts using sequence
equality alone, which cannot disambiguate identical copies.

From the repository root, verify the published summaries or reproduce
the experiment in a new private directory.

```sh
P=examples.research.duet.d4.exceptional
python3 -BS -m "$P" verify examples/research/duet/d4/data/exceptional
python3 -BS -m "$P" run "$(mktemp -d)/replay"
```
