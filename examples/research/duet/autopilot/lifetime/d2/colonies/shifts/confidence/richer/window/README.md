# Advantage in a balanced contest did not establish invasion

[First prediction](PLAN.md) · [Second prediction](ESTABLISH.md) · [Original contests](../arena/README.md)

This is the family from 12000009. The child needs two successes
on one food before acquiring some resistance to a bad meal. Its
actual parent can reach resistance on the first. A third controller
has the child's transition on the second success removed.

In the ecology where we found the child, the parent actually
outperformed it. We deliberately looked for a setting that favored
the intermediate strategy. This makes the following comparisons
specific to a selected environment and two relatives.

## Where the prediction came from

Of 132 [candidate settings](grid.csv), 96 met the surplus threshold
for all three controllers. In only three did the child have a higher
stationary income than both relatives. The largest minimum margin
was 0.00329 energy per offer at a switch probability of 48/512 and
a payment error probability of 9/64. This is a calculation on
indefinitely lived controllers with voluntary actions and pauses.

The [4,096 new finite lives](result.json) in that setting favored the
child by 1.51 energy versus its parent (paired standard error 0.48)
and just 0.042 versus the removal (standard error 0.47). The second
difference is too small to distinguish clearly from zero.

## When both start common

Start each side with 128 cells. In the [first 256 arenas](competition.json)
the child finished ahead of the actual parent 153 times, behind 102
times and tied once. Against the removal the counts were 160 and 96.
On [512 additional assignments](retake.json) it led the parent 289 to
223 (exact two-sided p = 0.0040), and the removal 286 to 226
(p = 0.0091). Both sets cleared the prespecified balanced tests.

The second neutral comparison of identical controllers led 274 to
234 with four ties. [Subtracting the matched neutral difference](paired.json)
in that set leaves a mean advantage of 7.60 cells over the parent
(paired standard error 8.12) and 18.07 over the removal (7.77).
The apparent size of the advantage against the parent is sensitive
to this check.

## When the child starts alone

Place one child among 255 parents. In each paired control change
the tagged child to another parent. The outcome is whether the
tagged family reaches 16 within 8,192 ticks. This happened
[549 times versus 518](rare.json) in 8,192 pairs. There were
424 child-only and 393 parent-only successes. Exact paired
p = 0.294. One child and two control assignments were censored.
Both the remaining uncertainty and the failures to establish matter.

The [separate single-birth replay](../fork/README.md) addresses
another mutation in 12000095. It preserves a whole evolving
population, permits further mutation and asks whether any relatives
remain. These are different hypotheses and different endpoints.
