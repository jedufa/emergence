# Why all 128 tested copies were blocked

This is a post hoc feasibility proof for the [original assay](PLAN.md).
None of the 128 sampled programs could meet the required post-gap
criterion on its assigned schedule, even allowing **any integer feedback
from 12 through 84** at every training opportunity. We found no evidence
of learning in this sample. Its zero passes cannot distinguish absence
of learning in the wider population from a task these particular copies
have no way to perform.

Hold fixed the initial state, genotype, gain, seven basal scores, update
rule, two cue readings, training cue order and common gaps. Opposite
histories are allowed to have different feedback. For each gap the
screen requires correct opposite actions on at least three of the
**same four** present cues, always from separate copies of one state per
history. Each mapping has two gather and two rest targets. Thus each
history alone must be capable of at least three hits across those
four forks. A history-dependent change of winner by itself is insufficient.

| Exclusion | Level | Order |
| --- | ---: | ---: |
| Fixed signs or common-gap motor ceiling | 66 | 54 |
| Bounded reachable states | 3 | 3 |
| Exact scalar reduction | 1 | 1 |
| Unresolved | 0 | 0 |
| Captured and tested | 70 | 58 |

These are disjoint stages. They exclude no uncaptured individuals.
The 384 lost origins supplied no eligible snapshots.

## 1. Motor ceiling

Undriven rows start at zero and cannot turn on. In the lower triangular
circuit, only a driven self-link or a row downstream of one can retain a
difference after six or more identical updates. This follows by induction
over row number. Every common interruption is longer. Allow *all* sign
assignments on driven rows, holding the others that must agree across
histories equal, and compute all seven motor scores. If no such group
permits both rest and gather, even a single jointly correct opposite
pair is impossible. The [enumeration](native.py) removes 120 copies.

## 2. Bounded reachable states

Propagate an integer interval per row starting at the true state. Add
each signed input interval to the weighted old intervals, reversing
endpoints for negative weights. Clip both ends at ±1023. This encloses
every possible next value, even when the bounds ignore dependencies
among rows. At the two gaps feed the fixed common readings and fork the
same box four ways. Allow every compatible sign combination independently
for each cue. When fewer than three forks admit their target in either
history at either gap, exclude the copy. Never exclude on a search timeout.
A possible state in a relaxed box need not be reachable.

This removes six more copies, all with a decisive query on the unsplit
box. The [certificates](data/bounds.json) list the boxes, targets,
search counts and any relaxed examples. For instance, UID 171472 in
origin 1793857221 has a first row already at +1023. Positive inputs
keep it saturated. Despite changing scores elsewhere, rest at 243
beats gather at 239.

## 3. Two exact reductions

**Level, key 1782673448, UID 166592.** Exhausting the 81 hidden sign
tuples shows that the winner depends only on the first row. It rests
when the row is positive and gathers otherwise. That row updates as

$$h'=\operatorname{clip}(x-h,-1023,1023).$$

Two equal cue readings therefore give
$h''=\max(h,x-1023)$ for the four positive cue levels. The sign of
$h$ is preserved for every integer from −1023 through 1023. The four
forks must produce a single action. At most two can be correct.

| Gap length | Before, informative / opposite | After, informative / opposite | Choices across all four cues |
| --- | ---: | ---: | --- |
| 22 | −36 / 108 | −36 / 108 | gather / rest |
| 25 | −36 / 108 | 84 / −60 | rest / gather |

Repeated 48 readings alternate these values. The previous consequence
really can control the action. It cannot change which *cue* calls for it.
With only the first self-link removed, all these choices became rest.
A sham copy and exact restoration recovered every original state, score
and action. This is a causal mechanism example on one historical copy.

**Order, key 1793302850, UID 167077.** Initial values are (66, 0, −66).
Every row subtracts its own old value and senses respectively the
reading, zero and its negative. Symmetric clipping preserves the form
$(h,0,-h)$ for every reading. Rest wins on all three possible sign
tuples, beating gather by 130 every time.

Both reductions were [checked natively](mechanism.py) for all 2,047
scalar starting values and all four cues in both builds. The results
and intervention traces cover [34,792 scalar updates](data/mechanism.json)
per build. An independent implementation reconstructed the exclusions
from the raw captures. Changing the receptor, readout, present cues,
physiology or selection rule creates a different question.

## Replay

From the repository root, recompute the [interval and sign checks](bounds.py)
then rebuild the native reductions.

~~~sh
M=examples.research.duet.autopilot.lifetime.reversal
python3 -BS -m "$M.bounds"
python3 -BS -m "$M.mechanism"
python3 -BS -m unittest "$M.test_bounds"
~~~
