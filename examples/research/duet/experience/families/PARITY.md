# Does the identity bit explain early establishment?

The serial kernel supplies a signed feature at index 13 that exactly
indicates whether the agent's ID is odd. IDs are sequential. Founder
parity predicts founder mating type, and an earlier birth changes the
parity of later children. In the [single-birth study](PLAN.md) we saw
an example in which reusing a vetoed birth's ID changed survival.
Several channels are possible, including later mutation draws. Here
we vary the **input** only, never the ID or RNG addresses.

Use 256 new seeds 4240000029 + 10459 × i for i from 0 to 255. Same
independent random founder design as the [opening](../opening/PLAN.md)
with personal bills and clocks masked. Cross the 2,400 opening and
the never-open law with the following.

1. Keep parity as it was.
2. Set the identity input to zero for everyone from tick one.
3. Keep it only for founders. Remove the bit from every newborn.
4. Replace it for everyone by a fixed individual sign. For each
   consecutive pair of IDs (1,2), (3,4), etc., randomly flip the
   orientation using a new seed-specific counter address shared by
   that pair. Each pair still gets one positive and one negative.
   Keep the same sign for life. No changes to the alleles.

Through 4,800 ticks retain all starts. For each version test increased
survival from the opening (four tests). Within the opening compare
native against each alternative for births to two nonfounders at
2,400 and for survival at 4,800 (six tests). Estimate all effects
by seed, two-sided exact sign on differences dropping ties with
factor ten. Require positive direction and adjusted p below 0.05 for
each opening advantage. Require both endpoints with adjusted p below
0.05 in consistent directions to claim a benefit or cost of a specific
bit. No non-significant difference establishes equivalence. Record
first births separately and require identical first births in each
founder-only and native pair. On seed indices 0,32,…,224 replicate
all cases through a second implementation and compare the no-change
arms with the original opening code (no parity patch). Check all
seven action outputs, parity masks and unmodified genomic values.

The signs in the shuffled condition are deterministic and assigned
in pairs. They need not be statistically independent of mating type
in a finite population. As soon as decisions diverge, all later
events may diverge as well. No claim that renumbering alone changes
a single behavioral input follows.
