# Do frozen readouts answer genuinely new vectors?

29 December 2026 · [Original nonlinear comparison](../tree/PLAN.md) ·
[Association assay](../../association/PLAN.md)

The ordered-cue models passed all 32 changed questions for 207
individuals with nearest neighbors and 156 with a tree. The changed
tapes can still reach states already labeled during fitting. Freeze
this analysis after those results and before checking vector reuse
or scoring any new cue or distractor condition.

## Fixed fits

Reproduce the previous cohort and model digest from the same
34,215 individuals and 512 assigned origins. Keep both cue sets
separate. Use the same selected tree, quadratic when feasible, and
nearest-neighbor table. Fit on the original 16 questions only.
Freeze these rules for every comparison. Keep every fitted individual
including previous transfer failures. The 384 early losses remain
unknown. Do not select or refit based on any changed trial.

## Fixed changes

1. Recheck the 16 timing and 16 outcome-amplitude questions from
   the previous study, separately and pooled.
2. Keep the original gaps six and seven, outcomes 12 and 84, and
   the same four histories and two queries per history. Cross cue
   pairs (24,72), (18,78), (30,66) with filler readings 48, 36, 60.
   The first pair with 48 is training and excluded. Change both
   historical cues and the query cues together. Each cue set keeps
   its repeated-level or ordered-pair form. Replace every filler
   reading, both between demonstrations and during the final gap,
   with the designated value. All histories and targets within an
   arm share that value. These are imposed distractors and need
   not be neutral to the controller.
3. Score each new arm on its 16 questions. Also pool the two cue-only
   arms, the two filler-only arms, the four combined changes, all
   eight new arms (128 questions) and every changed trial including
   the earlier 32 (160 questions).

## Report

Require every answer for a pass on each comparison. Count fitted
individuals and distinct origins. Split both fitted and perfect
counts by whether all, some or none of their changed questions
return a vector in their own 16 training examples. Equality means
exact integer identity on all raw hidden rows, independent of target.
A vector absent from training counts as new on every occurrence.
Count correct and total questions separately on seen and new vectors.
For each comparison count fitted individuals with no opposed target
collision across training and the complete named set. These are upper
bounds if labels were supplied. Validate transfer counts against the
previous receipt. Cross-check states with both readers and retain
only aggregates and digests.

Predict that some of the 207 ordered-cue nearest-neighbor successes
use only seen vectors and some use at least one new vector. Predict
fewer than 207 perfect nearest-neighbor outcomes on the 128 new
questions and no fitted method passes all 160. A changed vector may
differ in only an irrelevant coordinate. Fixed external decoding,
even under these changes, cannot demonstrate learning or fitness.
