# How far is a feedback-dependent choice from one point edit?

**A single edit could sometimes connect a difference in history to a
different action. None produced the complete reversal behavior.** With
the original encoding, five sampled level controllers and eight order
controllers gained a post-gap action switch under at least one proposal.
The [registered experiment](PLAN.md) is a cold-start diagnostic on the
same [512 assigned origins](../reversal/README.md). Every sampled
controller starts with zero private state, including the intact control.
No edit was made to a living world.

## Matched opportunities

| Quantity | Level | Order |
| --- | ---: | ---: |
| Assigned / sampled / empty | 256 / 70 / 15 | 256 / 58 / 7 |
| Present-site ±1 attempts | 4,176 | 4,588 |
| Changed allele after clamping | 4,160 | 4,582 |
| Changed expressed coefficient | 3,254 | 3,514 |
| Independent dense checks | 625 | 545 |
| Full screen passes in any arm | 0 | 0 |

All 8,764 attempts ran in each of five conditions with both native
builds. Every response matched. The independent Python checks covered
every intact individual and one digest-selected attempt per nonempty
individual per encoding. The physical address map covers each present
base once. Silent and clamped attempts stayed in the denominator.
There were 43,820 edited evaluations and 640 intact ones per build,
with only 128 independently sampled controllers.

## Where the difference emerges

Each cell gives the number of intact controllers with at least one
post-gap winner change, the additional controllers with at least one
gaining proposal, and the change in mean switch probability in percentage
points. The mean assigns equal weight to sampled controllers, averaging
over every proposal within each, including damaging ones. An empty
controller contributes zero gain. All entries use the same gap schedule.

| Encoding | Level, intact / gained / change | Order, intact / gained / change |
| --- | ---: | ---: |
| Raw | 1 / 5 / +0.256 | 0 / 8 / +0.365 |
| Cue | 2 / 6 / −0.004 | 0 / 9 / +0.406 |
| Feedback | 1 / 3 / +0.118 | 0 / 6 / +0.288 |
| Both | 2 / 3 / −0.174 | 0 / 6 / +0.354 |
| All | 4 / 9 / +0.157 | 2 / 19 / +1.096 |

Centering cues and feedback together changed the **mean effect of
an attempted edit** by −0.430 and −0.011 percentage points relative
to raw inputs. The largest apparent improvement in Order came from
also centering the shared interruption. Changing only that common
reading from 48 to zero increased switching attempts from 22/4,588
to 393/4,588. Both conditions encode exactly the same task information.
An interruption at a fixed positive reading can itself drive the
controller. Never assume a constant input is physiologically neutral.

For example, level origin 1781205114, UID 159693, gained a switch on
all eight matched probes when the second strand's first receptor allele
increased by one. Both opposite actions were appropriate only twice
per gap. The informative windows were 7/16 and 10/16. An edit that
makes memory visible may still be poor at the task.

These are descriptive within-origin comparisons. No inference about
realized mutation rates, costs across births, inheritance or survival
follows. Re-encoding changes representation, without adding information.
Moving a winning action and adapting to its consequence remain distinct.

## Reproduction

Run from the root with a C++20 compiler.

```sh
M=examples.research.duet.autopilot.lifetime.access
python3 -BS -m unittest "$M.test_access"
python3 -BS -m "$M.run"
```

[Summary](data/summary.json), [level](data/level.jsonl) and
[order](data/order.jsonl) retain counts, first examples and complete
input and output hashes. Optional `--raw DIR` writes local transcripts.
Each output line begins with seed, ordinal, strand, site, sign, changed
and expressed indicators. Ordinal zero is intact. Each arm in table
order contains 18 integers. Each polarity contributes hits, misses,
two post-change hit counts and two final-eight counts. The remaining
six give hidden, score and action differences among eight matched
probes, joint hits per gap, and the screen. Native restoration reruns
the unedited assay following all proposals.
