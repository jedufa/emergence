# Following an evolved calculation through 204,175 births

**The winning lineage acquired a way to compare two earlier energy
balances. We can reconstruct its five inherited components, remove
them, and test which animals collected the food.** The original
experiment provided a balance sensor, mutations and an ecology in
which this particular comparison could help. No subtraction rule,
three-unit program or action based on a remembered outcome was
inserted into the agents. The observer's comparison is separate
from the evolving controller.

Start with [the history and its selection](../opening/SHARED.md).
This was the first shared-cost survivor in file order. The
[short replay](../cockpit/README.md) depicts a different opening.
For the calculation below run the following from the repository root
on little-endian Linux, with Python 3.10+ and a C++20 g++.

```bash
python3 -BS examples/research/duet/experience/origin_link/replay.py
```

This runs one population continuously to tick 72,000. It reads no
saves. After the last tick it checks the recorded history and ten
analysis tables. Add `--alternate` for the other eligibility
implementation and `--out run-4130827752` to retain the recordings.
The later experiments below intentionally vary this history. See
[reproduction commands](README.md) for all of them.

## The measured computation

Order the recorded energy balances A, B and C from newest to oldest.
The most frequent structural three-reading path at 57,600 used memory
units 0, 1 and 2, present in 278 of 512 agents. The [first plan](PLAN.md)
chose the path on this census. The two successive links **failed**
when kept without the other links. A shortcut from unit 0 straight to
unit 2 was also important. That prompted [a sharper test](DIFFERENCE.md).
At each update the circuit reads the preceding states of the other
units. The direct and indirect routes therefore carry different dates.

* Unit 0 stores the negative balance. Its stored value now is −A.
* Unit 1 negates the preceding value of unit 0. Its value now is B.
* Unit 2 adds the preceding values of 0 and 1. Its value now is C−B.

Balances clip at 1,023 on entry. The identity held for all 1,048,576
possible ordered pairs of clipped B and C and every observed matching
state. It is insensitive to the latest balance in this unit. A gain
from C to B makes the contribution of unit 2 favor gathering over
rest in the matched carriers. A loss pushes the other way. The sign
is used in the motor scores. Other terms and five other possible
actions can still win. Neither the balance nor its change reports
food quality directly. The energy reading includes payments and costs.

That delay has a use here. Every site has two interleaved streams
of food quality. Each persists for eight observations of its own
stream before a redraw. An agent staying put can use the outcome
two ticks ago to decide about the same stream. The environment
provides this opportunity. [Timing and assignment tests](USE.md)
check how specific the resulting behavior is.

## Reconstructing the five changes

We tracked both memory copies of everyone alive at 57,600 and 72,000,
reconstructing 7,451 distinct transmissions into 2,040 recorded copies.
A separate implementation redrew the inherited parental side, applied
point edits and length changes from the empty founder, and rebuilt
every hidden state from recorded readings. The result matched the
physical alleles and hidden values. A tag follows a particular change
from zero through magnitude changes until the sign is lost.

On one focal copy, the initial empty material came from founder 198,
side 0, via child 257 at tick 6. It first added a blank unit at 9,645.
It reached width three at 26,966, shrank to two at 28,292 and returned
to three at 33,595. Here are the origins of the five most frequent tags
among final aligned carriers, all on that same transmitted line.

| Tick | Child | Copy | New nonzero contribution |
| ---: | ---: | ---: | --- |
| 22,551 | 63,306 | 0 | Negative energy input to 0 |
| 34,502 | 98,476 | 1 | Positive rest output from 2 |
| 35,370 | 101,180 | 0 | Positive link 1 → 2 |
| 40,203 | 116,174 | 0 | Negative link 0 → 1 |
| 44,180 | 128,238 | 1 | Positive link 0 → 2 |

This is the path to one observed copy of agent 203174. The final
edit occurred when this copy had width **four**. The first detector
in the world appeared earlier. The wider circuit can mutate, clip
or cancel individual contributions. Genes with the five tags can
be present without producing the alignment in the paired agent.

## Every birth, including failures

The [complete reconstruction](ALL_BIRTHS.md) replayed inheritance for
every birth, checked 13,864 living agent records across all 28
post-initialization boundaries, and kept all extinctions of the
**computation**. An independent native calculation checked each cell
of the birth-window and continuous-period tables from the event ledger.

| First tick | First agent | Last observed tick | Peak carriers | First agent's living descendants at 72,000 |
| ---: | ---: | ---: | ---: | ---: |
| 42,859 | 124328 | 42,958 | 1 | 0 |
| 43,562 | 126442 | 43,656 | 1 | 0 |
| 43,944 | 127546 | 72,000 | 499 | 508 |

All three starts and the focal event at 44,180 acquired their own
copy of the final connection on material already carrying the same
four older tags. These occurrences are related. **Every final agent
descends from both 127546 and 128238. None of the 1,016 final memory
copies passed through 127546. All passed through side 1 of 128238.**
See the [shared family and separate transmissions](EARLIER.md).

Of 42,423 aligned newborns, 42,066 received at least one parental
copy already aligned in isolation before edits. In another 338 the
unedited pair worked together although neither copy worked alone.
The remaining 19 required edits and lacked a working individual
copy. In 19 of the first group the unedited pair would have cancelled
the alignment. Overall, 38 of the actual pairs needed a birth edit.
This accounting concerns only the computation at addresses 0,1,2.

| Tick | Living | Aligned | Carry all five on one copy | Both |
| ---: | ---: | ---: | ---: | ---: |
| 45,600 | 512 | 40 | 24 | 22 |
| 48,000 | 512 | 71 | 21 | 18 |
| 57,600 | 512 | 217 | 304 | 215 |
| 61,200 | 336 | 312 | 321 | 310 |
| 72,000 | 508 | 488 | 504 | 487 |

The sharp increase in prevalence after risk rose came with a decline
in population followed by renewed growth. This rise alone does not
distinguish selection on the comparison from selection on linked
features or demographic chance.

## Changing the historical record

Starting each time at tick zero we [withdrew one change](HISTORY.md)
at its original transmission, then allowed all subsequent mutations.
We checked the parent, original allele, mutation draw and changed
allele. Both implementations agreed on every recorded window.

| Change removed | Exact / aligned at 57,600 | Last tick | Alive at 72,000 |
| --- | ---: | ---: | ---: |
| None | 217 / 217 | 72,000 | 508 |
| Energy input | 0 / 0 | 58,439 | 0 |
| Rest output | 0 / 0 | 58,453 | 0 |
| 1 → 2 | 0 / 0 | 58,453 | 0 |
| 0 → 1 | 0 / 0 | 58,359 | 0 |
| 0 → 2 | 0 / 0 | 58,316 | 0 |
| Movement edit at the same birth | 150 / 139 | 58,730 | 0 |
| Both edits at that birth | 0 / 0 | 58,316 | 0 |

All eight populations still had 512 agents at the onset of the
challenge. Even an edit outside the five caused extinction.
The history was sensitive. The [interventions on the completed
population](USE.md) give more direct evidence for the role of the
comparison. The [independent repeat](REPLICATION.md) addresses how
often the mechanism recurred.
