# Can the original six rows reverse a response under different consequences?

29 December 2026 · [Prior detached test](../../association/README.md) ·
[Immediate scent limitation](../../reference/README.md)

**Scope.** Construct a synthetic positive control, starting at zero.
Use the archived diagonal circuit with up to six ordered rows, signed
ternary links, ±1,023 clipping, two strands bounded by ±3, motor gain
96 and seven actions. Fix the base score vector across all trials.
Give the controller only a sequence of positive scalar readings. No
label, time, identity, matching flag, trial index or correct action
enters it. All weights stay fixed within and across trials. No new
world, mutation run, population or proposed seed.

1. For a minimal test give one cue, then its consequence, then a
   queried cue. Level cues are 24 and 72. Consequences are 12 and 84.
   Require a unique gather win when the query matches a high-outcome
   cue or differs from a low-outcome cue, and unique rest otherwise.
   Cross both outcomes, both first cues and both queries (8/8).
   Neutral 48 readings may precede the exposure or separate exposure
   from query. Report exact timing and the assumed complementary rule.
   Predict a constructive example with a fixed, short timing. This
   test alone cannot establish retention over a long common history.
2. Seek the stricter [exact protocol](../../association/protocol.py)
   with both cue exposures and balanced outcome order. Require 8/8
   unique answers for both neutral gaps 6 and 7, with the same
   controller within one cue family. Report level and order separately.
   A single-gap success counts only for that gap. Evaluate nearby
   gaps separately as timing controls. Predict loss of strict success
   when self-links are removed in the long-gap test.

Use algebra or a bounded search over weights on these fixed inputs.
Treat all trials used for construction as design examples. Failure
to find a solution by search cannot prove impossibility. For successes,
record the exact two strands, which legal point edits or row additions
suffice in allele space, and every score and state needed to reproduce
the table. Cross-check the recurrence directly against both builds of
the [detached native reader](../../reversal/actor.cpp). Compare with
reset before query and identical sham. Show how changing the consequence
changes the sign of the gather-minus-rest contrast across matched
queries. Include an explicit all-ties or constant response control.

The supplied scalar sequence is an imposed input history. The energy
route receives a surviving individual's resulting energy after action.
It cannot see current scent this way before that action. Expressibility
here does not show that an individual acquires this behavior naturally,
can realize the readings physically, evolves the proposed weights, or
updates its inherited synapses.
