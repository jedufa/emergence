# The same update rule evolved in independent colonies

29 December 2026 · [Protocol](PLAN.md) · [Results](results.json) · [Discovery reclassification](discovery.json) · [Live census](../wild/README.md)

After slow changes, **81 of 1,024** new colonies supplied a uniformly
drawn resident whose entire reachable behavior matched a four-state
adaptive rule. The same count was **17** when the rule stayed fixed
and **zero** with fair resampling. A colony that died contributed zero.
No successful controller or parent passed from discovery to confirmation.
This replicates the earlier 35, seven and zero in 512 assignments.

The exact test characterizes an inherited way of updating two pieces
of private information. A cell prefers one food sign. It also acts
as though a pause predicts either that food changes or stays the same.
A harmful harvest changes both. Before a gap, organisms with the same
preferred food can disagree about what will pay next. Which guess is
useful depends on the individual's experience.

## What was counted

Every pool started with 256 random tables. A first set duplicated
two-state tables without initially using the added states. The other
allowed unrestricted destinations and fresh upper action rows. Both
used all four states during evolution. The no-mutation condition used
the unrestricted start. No initial genome had the exact strategy.
For duplicated founders, all transitions point into two states at birth.
All 262,144 unrestricted founders were also checked directly.

| Founders | Change per gap | Occupied | Paired draw | Fixed-rule consistent | Exact draw | Any exact resident | Exact residents |
|---|---:|---:|---:|---:|---:|---:|---:|
| Duplicate | 0 | 1,024 | 94 | 69 | 17 | 134 | 4,529 |
| Duplicate | 1/16 | 909 | 124 | 107 | 81 | 236 | 18,725 |
| Duplicate | 1/2 | 410 | 0 | 0 | 0 | 0 | 0 |
| Unrestricted | 0 | 1,024 | 66 | 52 | 9 | 75 | 2,360 |
| Unrestricted | 1/16 | 433 | 38 | 33 | 21 | 73 | 5,429 |
| Unrestricted | 1/2 | 138 | 0 | 0 | 0 | 0 | 0 |
| Unrestricted, no edits | 1/16 | 429 | 0 | 0 | 0 | 0 | 0 |

All rows have 1,024 assignments. The paired score concerns eight
finite history tests. Fixed-rule consistency allows any reactions to
losses that cannot occur given a fixed rule and the observations.
The exact test covers every reachable history, including losses after
a rule change. The three draw columns overlap. The final two columns
look at all residents. Related cells can share one origin.

In four of five planned comparisons the slow condition won with
a two-sided paired sign probability below 0.01. For duplicated
founders, slow versus fixed was 80 wins, 16 losses and 928 ties.
With unrestricted founders it was 21 wins and nine losses. That
difference missed the threshold, with p = 0.04277 before multiplying
by five, 0.21387 after. Every other case passed. The weaker evidence
in unrestricted starts matters. Founder scheme changed many things
at once, including how often any cell survived.

The census identifies a reliable behavioral equivalence, including
an exact match to a simple adaptive competitor. It cannot by itself
tell us which residents lived long enough to use it. See the [actual
lives](../wild/README.md), [detached tests](../trials/README.md)
and [physical intervention](../native/README.md).

## Reproduce

From the repository root, with Python and g++ available, use fresh
output paths. The two hidden-update timings produced identical
ledgers for every assignment and checkpoint.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.confirmation
d=examples/research/duet/autopilot/lifetime/d2/colonies/shifts/confirmation
python3 -BS -m "$m.generate" copies --jobs 4
python3 -BS -m "$m.generate" shadows --early --jobs 4
diff -qr copies shadows
diff -qr copies "$d/ledger"
python3 -BS -m "$m.check" --confirmation copies | cmp - "$d/results.json"
python3 -BS -m "$m.check" | cmp - "$d/discovery.json"
```
