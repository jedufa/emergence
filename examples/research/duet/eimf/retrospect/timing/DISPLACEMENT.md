# A finite test for immediate displacement

Supplementary design fixed on 29 December 2026 after observing that some
first gains did not survive the placement queue. The earlier redirection
of birth 151944 to slot 140 in pool 7000984 was chosen after inspection.
That outcome is already known. This follow-up asks how often a comparable
result occurs across the complete set of legal choices of the **displacer**.

Use every same-tick first-gain loss among the 768 preassigned donors in
[PLAN.md](PLAN.md), in donor order. Verify their identities against the
frozen timing receipts. This conditions on a rare event. Never use these
births as an unselected sample of all gains.

1. Reconstruct the tick through placement of the gained child in its
   actual slot. Identify the first subsequent proposal that displaced it.
   At that draw the pool must be full. Keep the original space draw, then
   substitute each legal destination 0 through 255 in turn. Keep the rest
   of the queue, subsequent draws, decisions, mutation and eviction laws.
   Record the individual displaced instead. Another later proposal in
   this same tick may still remove the entrant.
2. Keep the edited table and compare its immediate parent table under the
   identical destination change. Preserve energy, start state, sign and
   regime. Both versions use the same historical process streams. Never
   pool this with the independent fresh continuations or an intervention on
   the entrant's own destination.
3. Count surviving kin and the uninterrupted tracker line 512 ticks after
   the birth, then at the historical cutoff. Censor a 512-tick observation
   beyond the cutoff. Keep the original destination separate from all 255
   alternatives. Require reproduction of the known slot-140 result.
4. Report both the frequency of kin presence under redirection and the
   paired edit-minus-parent difference. An edit that helps in one
   destination can hurt in another. No stream resampling, optimization,
   efficacy threshold or inference over independent evolutionary origins.

The 255 alternatives are equally likely conditional on this one draw
missing the newborn, with all earlier history fixed. Each redirection also
changes which individual is displaced. An outcome frequency across this
finite set cannot give a general probability of rescue in other histories.
