# Can a small nonlinear rule use the remaining differences?

29 December 2026 · [Plan](PLAN.md) · [Earlier analysis](../magnitude/README.md) ·
[Original assay](../../association/README.md) · [Counts](results.json)

**On ordered cues, a frozen nearest-neighbor table answered all 32
changed questions correctly for 207 individuals from 45 origins.** A
fitted tree did so for 156 from 40 origins. These outcomes contradict
the prediction that no fitted rule would pass all four tests. The
new input sequences may produce previously seen private vectors.
These counts alone leave the extent of exact reuse unresolved.

## Original questions

The 279 ordered-cue individuals without a conflicting vector came from
51 origins. Two individuals from two origins fit a depth-two tree with
four leaves. Three from a single origin admitted a strict quadratic
rule. Both existence predictions held. Integer cancellations ruled out
quadratic solutions for the other 276.

The fallback fit the other 277 ordered-cue individuals with six to
twelve leaves and selected depths three through seven. The most
frequent shape, 170 cases, had depth five and ten leaves. Depth is
a property of the chosen minimum-leaf solution. Other solutions could
have smaller depth. [All sizes](results.json) include origin counts.

Only one repeated-level individual qualified. A tree with eight
leaves at depth four and a nearest-neighbor table fit its original
questions. A strict quadratic was impossible.

## Changed questions

Each cell before the last column counts ordered-cue individuals who
answered every question in the named set correctly. Amplitude columns
use the indicated gap and changed outcomes. The tree total combines the
two subgroups immediately below it. The last column counts individual
answers across all four changed tests among fitted individuals.

| Rule | Fit 16/16 | Gap 5 | Gap 8 | Both gaps | Amp. 6 | Amp. 7 | Both amplitudes | All 32 | Correct / asked |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tree | 279 | 231 | 224 | 213 | 167 | 163 | 160 | 156 | 8,198 / 8,928 |
| Depth at most two | 2 | 2 | 2 | 2 | 0 | 0 | 0 | 0 | 56 / 64 |
| Fallback | 277 | 229 | 222 | 211 | 167 | 163 | 160 | 156 | 8,142 / 8,864 |
| Quadratic | 3 | 1 | 2 | 0 | 2 | 0 | 0 | 0 | 83 / 96 |
| Nearest neighbor | 279 | 269 | 259 | 253 | 220 | 215 | 212 | 207 | 8,606 / 8,928 |
| Collision-free ceiling | 279 | 279 | 271 | 271 | 267 | 265 | 264 | 264 | — |

The joint ceiling of 264 comes from 50 origins. Even arbitrary lookup
could never pass the original and changed questions together for 15
of these 279 ordered-cue individuals. A failure by any one fitted
model does not exclude other fits on the same features.

For repeated levels neither fitted rule passed any full changed test.
The tree answered 14 of 32 correctly and nearest neighbor 13 of 32.
Both timing changes were collision-free together with the original
questions. Each amplitude change introduced an opposed collision.

## Scope

All 34,215 individuals from 128 origins receive both cue sets. The
other 384 of 512 assigned origins were extinct before sampling. Tests
of repeated levels and ordered cues may include the same individuals.
Members from one origin, and repeated questions to any one member,
cannot be counted as independent replications.

A deterministic classifier of a final vector has to give the same
answer whenever that vector recurs. We therefore fit only individuals
whose pooled vectors have no opposed targets at the two original gaps.
Every other individual necessarily fails at least one original question.
The earlier analysis found that even on this restricted cohort a single
weighted sum plus an intercept could never answer all 16 correctly.

## Fitting

Each model sees the raw private vector after both query readings.
The training set has four histories and two questions each at gaps six
and seven. All 16 labels are supplied. Rest and gather are the only
possible correct answers. There is no cue ID, gap or history index in
the feature vector. The native controller remains unchanged.

* The [tree search](models.py) tries every nonempty partition obtained
  by cutting one row between consecutive distinct values at that node.
  It adds the best leaf counts for the two children. Caching by subset
  and remaining depth keeps this exact. Identical partitions keep the
  first split. Ties go to the lowest row, then the lowest cutoff,
  recursively. Equality with a midpoint goes left. Prefer a minimum-leaf
  tree of depth at most two. If none fits, minimize leaves allowing
  depth up to 15. Every split removes at least one point on each path.
  An impure subset in the screened data has two distinct vectors, so
  the unrestricted search always has a solution.
* The quadratic rule adds all within-vector products, including squares,
  to the original rows. The [exact solver](../magnitude/separator.py)
  supplies one strict separating plane or a cancellation on those
  expanded features. An integer check verifies each certificate.
  Zero at a new query counts as a miss.
* Nearest neighbor stores every labeled example and uses squared
  Euclidean distance on unscaled raw values. An equal-distance tie
  between opposite labels counts as a miss.

## Transfer

The fitted rules stay fixed. Two timing tests use gaps five and eight
with the original outcomes 12 and 84. Two amplitude tests use gaps six
and seven with outcomes 24 and 72. The neutral reading is always 48.
Each test requires eight correct answers. The joint counts require
all named tests to pass for the same individual. We also pool training
and test vectors and count individuals free of opposed targets. This
is the exact ceiling for arbitrary deterministic lookup **if** supplied
all those labels. The frozen lookup receives only training labels.

The fitted rules are investigator-supplied binary decoders. Memorizing
16 labels supplies no evidence that the controller learned in its
lifetime. Nearby transfer tests reuse the cue identities and query
structure. Even perfect transfer would leave inherited action choice
and consequences in living populations untested.

## Reproduce

The first command verifies the saved comparisons and earlier receipts.
Full replay reconstructs the original classifications, checks both
state readers and all earlier linear certificates, fits the three rules
and scores the changed tapes. Only aggregates and digests are retained.

```sh
m=examples.research.duet.autopilot.lifetime.d2.tree
python3 -BS -m "$m.run"
python3 -BS -m unittest "$m.test_tree"
python3 -BS -m "$m.run" --replay
```
