# When can a hidden difference change a decision?

The [W32 Investigator](../INVESTIGATE.md) found two late cases in which
changing an old reading still affected private state after 64 more updates.
Both copies chose rest with identical scores. Continuing both copies with
the same additional readings separates these cases. **One can change its
decision after eight more readings. The other always rests while the base
scores stay fixed.**

This is a post hoc CPU calculation on detached copies. It changes no
organism, selection rule or existing EIMF evidence grade. A reading here is
an input to the controller. A living individual may never receive the tested
sequence. These results establish neither learning nor physical advantage.

## Reproduce from the repository root

Run `python3 -BS -m examples.research.duet.eimf retrospect explain` for the
brief or append `--json` for the complete sealed record. The focused tests
run with `python3 -BS -m unittest examples.research.duet.eimf.retrospect.test_explain`.
The [implementation](explain.py) uses the [original mixed draw](../investigate.py)
and its pinned source bytes. The parent digest is
`e9c1eb5c5dc8f1de348ec7cc4444965ba0574154a61d0cd57d9f4b4c4ff3052c`.
The raw [capture export](../captures.py) supplies the matching coefficients
by tick, origin and UID. Drawing again under the export's study ID would
change the sample.

At tick 2,382 the draw retains 28 of 256 assigned origins, including nine
captures. At tick 57,596 it retains 11 of the same 256, again including nine
captures. All 21 selected losses remain visible. Sixteen capture pairs have
equal final states, so identical future inputs cannot distinguish them. We
apply the same search to every sampled case before attaching its selection
reason. The two remaining cases are the known late observations. These
counts describe the draw and cannot estimate prevalence.

## What the search checks

Use the seven recorded readings in one copy. Replace just the oldest with
the adjacent reading in the other. Continue from the archived prefix using
the [existing controller](../../autopilot/lifetime/reversal/native.py) and the
same 64 synthetic inputs as the parent investigation. Hold all seven base
scores fixed. Now allow each additional reading, independently, to take any
integer value within four of the last recorded reading. The prior 64 inputs
remain fixed. No bound on the change between consecutive readings applies.

The [search](suffix.py) receives a trusted `native.Model`, two complete
states, a nonempty alphabet of distinct integers in 0 through 1023, a depth
from 0 through 64 and a budget from 0 through 300,000. The default horizon is
eight. The budget counts ordered state-pair and input transitions per layer
per capture. Replay, controls and separate score probes sit outside that
count. The alphabet must be valid at every step independently. A generator
with memory would require its state in the search key.

All row, action and step indices begin at zero. The initial state pair is
recorded first, in original then edited order. The model updates all rows
together from the old state and clips each to the range −1023 through 1023.
The output adds the motor-weighted signs of the new state to each base
score. The lowest index among tied maxima wins. The JSON arrays
`sense`, `links`, `base` and `motor` specify the integer equations

$$
h'_i=\operatorname{clip}\left(s_i x+\sum_{j=0}^i L_{ij} h_j\right),
\qquad S_k=B_k+\sum_j M_{kj}\operatorname{sign}(h'_j).
$$

The result has exactly one of five meanings.

- `EXCLUDED_IDENTICAL` means both complete states already agree. Their
  common deterministic dynamics preserve equality indefinitely.
- `EXCLUDED_FIXED_WINNER` gives a winner for every possible hidden state,
  even an unreachable one. For the zero-state winner $a$, the least possible
  margin over rival $b$ is $B_a-B_b-\sum_j|M_{aj}-M_{bj}|$. The margin must
  be positive against every earlier index and nonnegative against later
  indices. A failed bound leaves the search open.
- `DISTINGUISHED` supplies a shortest sequence and the number of separating
  words of that length. The empty sequence counts. Among all shortest
  sequences choose the one maximizing the smallest absolute final coordinate
  across both copies, then the lexicographically first. This favors an
  example away from sign boundaries when possible.
- `EXCLUDED_THROUGH_BOUND` covers only the requested alphabet and horizon.
- `UNKNOWN` means the next complete layer exceeds the remaining budget.
  Only completed layers support an exclusion.

At each depth merge identical ordered pairs of full integer states and
sum their path counts. This preserves every possible continuation under a
common, memoryless alphabet. Counts must sum to the alphabet size raised to
the depth. Breadth-first traversal checks every shorter word before
returning a witness. A repeated pair can represent many words.

For a split, the reader tests whether step parity and a single row's sign
determine the winning action over **both copies at all reached steps**.
It emits only combinations that occurred. An independent row has update
$h'=a h+b x$ whenever its whole interval stays within the clipping limits.
In this case the final affine expression has coefficients $a^t$ on the
starting state and $b a^{t-j}$ on input $j$ for $j=1,\ldots,t$.
The program withholds this simplification if the interval test fails.

## The eight-reading result

For origin 1728834538, UID 160214, the first row starts the new test at
−30 versus −35. Its update is $h'=-x-h$. The only matching one-row rule
in this search uses row zero. Odd steps always choose rest. At even steps
the copy gathers exactly when this row is zero or positive. Over the eight
readings in 54 through 62 the search recovers

$$
h_8=h_0+(x_1-x_2)+(x_3-x_4)+(x_5-x_6)+(x_7-x_8).
$$

Each pair contributes at most eight. Three pairs cannot reach 30 and four
reach at most 32. A split needs a sum of 30, 31 or 32. Relative to the
maximizing word, the eight inputs can lose a total of zero, one or two
units in 1, 8 or 36 ways. This independently counts **45 of 43,046,721**
length-eight words. The exhaustive calculation uses 292,248 paired
transitions. The proportion counts strings and says nothing about how
often an organism receives one.

Repeating 62 then 54 four times gives first-row values +2 and −3.
The first copy gathers with 584 points against 242 for rest. The second
rests with 434 against 392 for gather. For this word, crossing the three
differing initial coordinates produces eight combinations. Every winner
follows the source of the first row alone. A serialization round trip keeps
the result. Removing self-links during the continuation makes the final
states equal. A shared reset before the continuation gives gather, while
silencing memory output at the decision gives rest. These interventions
test different mechanisms. The one-row rule is local to these two starting
states, frozen scores, alphabet and horizon.

## The fixed-winner result

For origin 1729823416, UID 162423, only action 1 receives a memory
adjustment. Even its maximum is −304. Rest stays at 353 with the nearest
competitor at 87. The smallest certified margin is 266. A separate
one-step scan over 0 through 1023 finds a score difference at 54 and
one with no zero coordinates at 55. Both readings fall outside this
individual's band of 140 through 148. Even there the winner stays fixed.
Changing ordinary scores reopens the question.

## Evidence contract

`explain.build(depth=8, budget=300000)` returns a payload.
`records.seal(explain.KIND, payload)` makes an
`eimf.retrospect.explain.v1` document. `explain.verify(document)` checks the
envelope and reproduces every field from the pinned archive. A new checksum
alone cannot validate an edited witness. Capture and common-input digests,
draw IDs and the parent digest keep this record tied to its source. Use
`explain.search(model, pair, alphabet, depth, budget)` for a new detached
case. The caller must establish provenance and state reachability separately.
The output carries no execution authority. No GPU equivalence was tested.

## Optional CPU cross-check

In a trusted checkout with the project's C++20 toolchain, run
`python3 -BS -m examples.research.duet.eimf.retrospect.check_native`.
The [manual test](check_native.py) pins direct comparison sources from
`26f7de424a45a63a68268dd39bac8da35769696c` and uses the existing
[actor](../../autopilot/lifetime/reversal/actor.cpp) build helper in temporary
directories. The full source revision identifies the remaining dependencies.

Each of the two build modes must agree with the Python transcript on all
371 segments and 3,194 input updates. The comparison covers every hidden
coordinate, all seven scores and the first maximizing index. It includes
both historical pairs, every one of the 45 separating words on all eight
hybrid states, two immediate probes with no gap, the disabled and reset
controls, and both copies of the separate reading-55 probe. The transcript
SHA-256 is `69786d596311134fcb2ba10575d5267bef22453f7b59827f683f3e328b1ded79`.
The compiled check tests these trajectories. The shortest-length result
comes from the exhaustive paired search.
