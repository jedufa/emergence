# Test the two remaining reachable thresholds

This is a follow-up to the [first design](PLAN.md) using the same seeds.
During the initial run we saw zero births in the first few windows of
the high group and inspected the initialization. The first 33 of 96
histories were available. Keep the 90 arm and all earlier tests. It was
a poor choice for comparing *viable* pressures.

The prepared cutoff is 64. Gather scores 32 times (8 minus the integer
quotient of energy by 8) and rest scores zero. No initial circuit,
no random ties, and rest is action zero. A founder gathers up to 63
and rests from 64. With trait two zero, a successful gather produces
at most four energy and costs one. Rest cannot add net energy. Before
any birth the maximum possible balance is therefore 66. Eligibility
90 cannot create a child. Ordinary mutations arrive only at birth.
Below 64, thresholds 40 and 60 allow exactly the same founding pairs
but their descendants can diverge.

## Additional comparison

Repeat the full protocol at 65 and 66, paying 15 per parent as before.
Both thresholds are reachable on a specific balance path. In particular
12 gains of three allow a balance of 66. Availability of a suitable
neighbor with enough energy remains a separate constraint. Check actual
native founder scores for every balance up to 90, traits and tie mask.
Compare 65 vs 60 and 66 vs 60 using the same three directions and
each new threshold's intact vs restricted survival. Apply the same
two-sided sign procedure with factor eight for this follow-up only.
Retain zeros. The 60 comparator is reused. Keep these exploratory
results separate from the original three groups. Report source losses,
the early and late birth counts and the rankings even if survival falls.
