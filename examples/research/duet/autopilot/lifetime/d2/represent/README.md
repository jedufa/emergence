# Six existing rows can reverse a response after different outcomes

[Plan](PLAN.md) · [Construction and search](DESIGN.md) · [Signed strands and results](results.json) ·
[Original association test](../../association/README.md) · [Immediate scent test](../native/PLAN.md)

**A hand-built recurrent controller answered all eight ordered-cue
questions at both prescribed gaps.** It used the existing six rows,
fixed alleles and one positive scalar at a time. Both native builds
reproduced every state, score and action. The prior 34,215 archived
controllers had no perfect answer on this test. The construction
establishes an ability of the algebra. It gives no evidence that
evolution discovered it or that a living individual experienced it.

## What changes a decision?

The two ordered cues are (24,72) and (72,24). Give the controller
both, in either order. The first is followed by 84 or 12 and a
neutral 48. The other receives the remaining consequence. After six
or seven neutral readings, ask about each cue on its own copy.
The correct action is gather for the cue followed by 84, rest for
the other. No correct answer or task flag is supplied. The imposed
consequence is independent of the action.

For example, show (24,72) first, then (72,24). Entries are gather
votes in units of 96. Rest gets their negative. Five other scores and
the fixed ordinary contribution are zero. Every shown answer has a
unique winner.

| Consequence order | Gap | Ask (24,72) | Ask (72,24) |
|---|---:|---:|---:|
| 84 then 12 | 6 | +1 | −1 |
| 12 then 84 | 6 | −1 | +1 |
| 84 then 12 | 7 | +3 | −1 |
| 12 then 84 | 7 | −1 | +3 |

Changing just the outcome order reverses which cue elicits gather.
Changing the presentation order with the outcome order fixed has
the same effect. A sign reversal is guaranteed for both questions
by the [row equations](DESIGN.md#the-six-row-solution).

## What the controls show

Counts require the right action **and** a unique maximum. Ties are
misses even when the lower action index happens to be correct.

| Design and treatment | Gap 6 | Gap 7 |
|---|---:|---:|
| Four-row prototype, ordered cues | 2/8 | 8/8 |
| Six rows, ordered cues | 8/8 | 8/8 |
| Same, sham copy before query | 8/8 | 8/8 |
| Same, reset before query | 4/8 | 4/8 |
| Same, diagonal disabled throughout | 4/8 | 4/8 |
| Same, all motors silent | 0/8 | 0/8 |
| Same, repeated-level cues | 4/8 | 4/8 |
| Separate level prototype, repeated-level cues | 8/8 | 5/8 |

The ordered controller is sensitive to details. It answered 8/8 at
each gap from 3 to 32. It scored 7/8 at 0–2 and 33–34, then 5/8
at 35–45. Adding one neutral reading at the beginning preserved both
prescribed scores. Changing the feedback pair from 12/84 to 11/85
also preserved both. Changing to **13/83 dropped the gap-six result
to 4/8** while retaining 8/8 at seven. These extra probes were chosen
after construction. The two gaps reuse the same four histories. No
sample size or independent replication is implied.

## Why this leaves the immediate scent limit intact

The [native decision pathway](../../reference/README.md) adds an
inherited contribution from current scent to a memory vote made
from **earlier** readings. Its fixed pairwise scent slope still
prevents an immediate reversal. In the [physical update](../../../../experience/growth/field.hpp),
a surviving actor in this archived energy route receives its
resulting balance **after** the action. Its state can then influence
a later decision. Here the two numbers making up a question are
themselves fed through those private updates before reading the
motor scores. Current scent cannot enter these rows through that
path at the same choice. The alternate signal habitat supplies a
signal instead of energy. It does not supply both simultaneously.

The construction uses a zero initial state and fixed zero base scores
to isolate the computation. It gives no physical way to occasion the
required balances, and it does not reproduce an archived individual's
ordinary policy. A matched gather-minus-rest contribution below 192 in
absolute value cannot reverse the illustrated pairwise choices. Other
native actions might nevertheless win. Both designs have fixed weights
and changing private values. Neither changes an inherited weight.

## Check

Run from the repository root. The last command builds both native
observers in disposable trees and compares complete traces for all 864
segments, including resets, sham copies and exploratory controls. This
is 16,696 scalar updates. No population is launched.

```sh
p=examples.research.duet.autopilot.lifetime.d2.represent
python3 -BS -m unittest "$p.test_represent"
python3 -BS -m "$p.run" --native
```

[The verifier](run.py) also checks the independent packet reader
against the direct equations. Omitting `--native` checks the Python
readers, input and output digests and the aggregate alone. The
[detached native reader](../../reversal/actor.cpp) is unchanged.
