# Could a small nonlinear rule use the hidden state?

29 December 2026 · [Joint raw-state test](../magnitude/PLAN.md) ·
[Original histories](../../association/PLAN.md)

The earlier comparison found one level and 279 ordered-cue cases
with no opposed raw-state collision across both gaps. None admitted
a strict affine classifier. Freeze three nonlinear alternatives
before fitting them. Retain all 34,215 individuals and 512 assigned
origins as the reference. Opposed raw-state collisions rule out
every deterministic classifier on the same features. The two cue
sets are separate analyses with possible overlap in individuals.

## Fit on gaps six and seven only

Use the exact original 16 final hidden vectors and binary rest or
gather targets per individual and cue set. Expose no other feature.
Correctness requires every answer. Record how many individuals and
distinct originating populations pass. Fit and score each method
separately. Do not select among them by transfer performance.

1. Find a decision tree of depth at most two, minimizing leaves.
   Each split tests one raw row against a midpoint of consecutive
   distinct values at that node. Smaller or equal goes left. Use the
   lowest row index, then the lowest cutoff, recursively, to break
   equal-leaf ties. If no such tree fits, find a minimum-leaf tree
   under the same rules without the depth-two limit. Enumerate all
   nonempty splits by exact subset recursion with memoization.
   Sixteen observations require at most 16 leaves and depth 15.
   Report the selected depth and leaf counts. Freeze the shallow fit
   when available and the fallback otherwise.
2. Fit one strict affine rule to the raw rows and every product of two
   rows, including squares. Append products in lexicographic row order.
   Use the previous exact solver and independently verify integer
   separation or cancellation on the expanded features.
3. Memorize the training vectors. Predict the class of the nearest by
   unscaled squared Euclidean distance. Opposite targets at equal
   minimum distance count as a miss. This is a lookup baseline.

## Score once without refitting

Keep the original outcome amplitudes 12 and 84 for gaps five and
eight. Separately change outcomes to 24 and 72 at gaps six and seven.
Keep neutral 48 and cue identities fixed. For each fitted rule report
strict 8/8 at each test, both timing tests, both amplitude tests and
all four. Report total correct out of 32 as a secondary summary.
For each condition also check whether pooling the test and training
vectors creates an opposed collision. Such a conflict rules out joint
success on those vectors regardless of the fit. Check the same limit
over all four tests combined. Keep the two original gaps separate
from transfer. Validate the original cohort, classifiers, query labels
and controls. Retain aggregate counts and digests only.

Predict at least one depth-two fit and at least one strict quadratic
fit. Predict no fitted method passes all four transfer tests. These
are post hoc binary decoders trained on the answers. Even a transfer
success cannot establish an evolved learning rule or a benefit inside
a living, reproducing population.
