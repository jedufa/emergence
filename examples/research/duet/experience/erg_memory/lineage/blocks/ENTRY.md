# Did both competitors reach the challenge?

[Survival comparison](../README.md) · [Block design](PLAN.md)

The full survival margins already give a lower bound of 78 consistent
copy wins. Developmental deaths are included. The separate entrant
counts are known, but the approved summaries do not report the joint
entry of two growth rules. Check what that omission permits.

For each schedule block, a ten-bit success pattern requires entry for
every growth rule that had any success on that origin. The three
entry labels can otherwise overlap without limit in a table of counts.
If the maximum number with any success is no larger than every entry
total, one can assign **all** those origins to all three entrant sets.
Fill each remainder from all-zero patterns. Conversely, if the number
of all-zero patterns alone is at least every entry total, assign only
required entries among the successes and fill each set from the zeros.
These two assignments leave the entire ten-way survival table fixed.

Test both inequalities using the simpler union bound first. Also allow
for the third-reading substitution outcomes. Count a substitution
survivor as requiring entry for its growth rule. Check that the only
one was already an ordinary blank success. No independent draws or
identity linkage. Report if either extreme is ruled out. These are
compatibility statements about the **entry and survival counts only**.
No assignment is claimed to occur in an actual simulation or to satisfy
additional information about development, timing or the environment.
