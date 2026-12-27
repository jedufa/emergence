# A five-decision life changed a distant birth

Agent **98034** in world **3670150464** never reproduced. It lived one
tick longer with a changed memory input weight. In the shorter history
a different pair, seven grid moves away from the dying agent to one
of the parents, produced an extra child. Replaying all five actions on
the altered genotype restored the original population history.

The [prospective study](README.md) selected the mutation at birth.
The [follow-up](CHILDLESS_PLAN.md) selected this specific world
retrospectively from three survival contrasts in which the first
carrier left no children in either branch. This illustrates how a
change can matter without transmission. It cannot establish how
frequently a trace of this kind occurs.

## The exact decisions

At completed step 32,433, allele 0 of the first transmitted strand
changed from 0 to +1. It is the added sensor weight of unit 0.
The newborn scored +6 on the six-pair test. Reverting just that
change at birth yielded zero. The carrier started at 30 energy at
site 858. In the table, zero denotes death.

| Step | Intact action | Energy after | Prevented action | Energy after |
| --- | --- | ---: | --- | ---: |
| 32,434 | Gather, intake −7 | 22 | Gather, intake −7 | 22 |
| 32,435 | Gather, intake −7 | 14 | Gather, intake −7 | 14 |
| 32,436 | Gather, intake −7 | 6 | Gather, intake −7 | 6 |
| 32,437 | Attempt south, remain on site | 2 | Gather, intake −7 | 0 |
| 32,438 | Attempt south | 0 | Already dead | |

Both attempts used the ordinary movement action. A different choice
on an encountered trajectory does not establish that the young agent
learned from those three harvests.

## Why another pair was affected

At 32,437 both branches lost agent 96747. The prevented branch also
lost 98034. The [native birth allocator](../../../../../engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu)
orders successful local proposals by leader ID and takes the first
unused population slot. Birth processing stops when slots run out.

* In the intact world, child 98040 took slot 496 at site 208.
* After prevention, 98040 took slot 253 at the same site. A second child,
  98041, took slot 496 at site 697. Its parents were 97001 and 97548.
* Parent 97001 was at site 696 in both branches. The extra birth
  reduced its energy from 68 to 53 after the experimental fee split.
  The next step, this agent rested in the intact branch and gathered
  seven in the other. It finished at 53 and 59 respectively.

Among agents already present at the turning point, 97001 was the
first different end state and the first different action at a matched
site, resolving simultaneous cases by increasing agent ID. Population
counts remained identical over the recorded interval from 32,433
through 32,945. There were also immediate differences in food and
waste at site 858. These histories cannot tell us whether the distant
birth alone was necessary for the later survival difference.

## Replay the actions on the altered genotype

The controls leave later evolution unconstrained. When forcing an
action, the score adjustment selects that action before the ordinary
reference kernel advances. None of those ticks overlaps a sampled
decision probe. Every captured decision was checked by a second
one-step kernel whose entire resulting native row had to agree.

| Birth edit | Action override | Choices actually changed | End | Living | Matching intact windows |
| --- | --- | ---: | ---: | ---: | ---: |
| Kept | None | 0 | 72,000 | 455 | 28 |
| Prevented | None | 0 | 58,221 | 0 | 13 |
| Prevented | All five intact actions | 2 | 72,000 | 455 | 28 |
| Prevented | Fourth intact action only | 1 | 58,178 | 0 | 13 |
| Kept | Fourth prevented action only | 1 | 58,221 | 0 | 13 |

In the full replay, all six native states from the birth through death
matched the intact path byte for byte. The extra chromosome still
differed while its carrier lived. At death the living memory states
also matched. All 15 later window boundaries agreed on native bytes,
living memory strands, working state, silent lengths and the relevant
recorded history. The 13 earlier complete windows were shared.

Restoring the fourth action alone gave the child the extra tick,
yet it gathered on its fifth decision and the population later died.
Forcing the reverse intervention on the intact carrier restored all
28 ordinary measurement rows of the prevented path and all 15 later
state checks. The extra lifetime alone cannot account for this contrast.

## Reproduce

From the repository root with the panel created by [study.py](study.py).

```bash
p=examples/research/duet/experience/prospective
python3 -B "$p/childless.py" panel.csv childless.csv > impact.csv
python3 -B "$p/childless.py" panel.csv childless.csv --read | cmp - impact.csv
```

[The trace writer](childless.cpp) uses completed step numbers. The
first compilation found a local name collision and an unclosed
namespace. Both were fixed before any trace was generated.
