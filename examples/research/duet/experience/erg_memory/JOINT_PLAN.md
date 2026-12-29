# Does one growth rule consistently preserve the same origins?

Supplement to the expanded comparison, before viewing its outcomes.
The small cohort has one blank success nested among three copy successes,
and no intact fresh successes. Raw survival rates cannot tell us whether
changing how a memory unit is built changes *which* populations survive.

Use paired intact survival cells from all three growth comparisons.
For each fixed sample recover the range of possible counts for all
eight patterns of survival under blank, copy and fresh. If marginal
survivor counts are A, B and C, and inclusive pairwise intersections
are AB, AC and BC, the feasible triple intersection is the integer range

    max(0, AB+AC−A, AB+BC−B, AC+BC−C)
    through min(AB, AC, BC, N−A−B−C+AB+AC+BC).

Subtract this triple from each inclusive pair intersection to get the
counts surviving under exactly those two rules. Derive singletons by
subtraction. Report bounds on the number of origins with any success,
the number with exactly one, and those rescued by a different rule.
Predict a strict majority of origins with any success survive under
exactly one rule for every feasible triple count on the 8,154 extension.
A lower fraction bound at or below 1/2 leaves this prediction unsupported.
Never treat an unobserved survivor configuration as directly observed.

As a second sensitivity check after the full 131-index exclusion bound,
consider dropping every index whose food key occurs anywhere among the
development keys. This deletes 66 indices and leaves no overlap of roles
within the retained schedule. Without individual outcomes, a gap in
paired losses can decrease by at most 66. Report this bound separately.
A shared key can repeat the schedule offset and boundary draws even
though the challenge starts at absolute tick 57,600. Key separation
alone does not prove independence.
