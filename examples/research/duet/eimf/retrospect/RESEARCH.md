# What did evolution discover and then lose?

**Exploratory research, 29 December 2026.** The purpose of a formula is
to recognize a behaviour across different genomes and histories. Three
questions remain separate. Was it possible? Was it actually used? Did it
help the family survive? The answer to any one can differ from the others.

## A mutation that never had its first turn

The [four-row replay](d2/README.md) includes every birth in population
7000984. We found 39,585 different encodings and 9,469 distinct rules
for choosing from birth under the free offer grammar. There were 27,087
changes of rule between a parent and its child. Of the children with
a new rule, 197 were displaced on their birth tick.

The first newborn with the tracking rule was one of those 197. A scan
that began with the final population would have missed all 62 entries
into this family of rules. Two left relatives. None left a continuous
path of trackers to the cutoff. The newborn did not make a single choice.

In a [controlled replay](d2/DISPLACEMENT.md), redirecting the next arrival
let the newborn live. Keeping the same redirect but restoring its parent's
word isolated one altered bit. The first different decision occurred in
a grandchild, six ticks after an internal state diverged. The grandchild
refused a bad offer and finished the turn with 73 units of energy instead
of 64. Exchanging only the earlier state reversed this result both ways.
This gives a causal explanation for a particular choice in a selected
alternative history. It cannot establish why that family would prevail.

A two-origin discovery sweep on 7000984 and 7000985 found 18,025
different action graphs, including 158 gained in both origins and 17,551
gained somewhere but missing from both terminal populations. It counted
55,876 changes of rule, including 395 same-tick losses. The two origins
were chosen while developing the tool. They provide a reproducible test
of the search, with no population prevalence claim.

## What the smaller formulas tell us

The [W32 census](w32/README.md) found 281 additional individuals whose
dependence on history was invisible to a single next-offer probe. The
initial scalar test covered 609 of the 824 with a separating continuation.
The second pass covers the other 215 with 65 one-value, 115 two-value,
31 three-value and four four-value descriptions. A one-coordinate
explanation from the tested family is impossible for 150, demonstrated
by trajectories that agree on the proposed coordinate and later diverge.
The minimum width is still open for 29. A clever encoding or a different
observation clock would change the question.

The [Investigator explanation](EXPLAIN.md) asks a different question on a
fixed earlier draw. Of 39 selected records, 21 were losses. Of the 18
captures, 16 pairs already agreed internally. One hidden difference
could never overcome the ordinary score margin. The other required eight
additional readings in the chosen band. These counts must stay separate
from the full W32 census.

## Prior evidence and reproducibility boundary

The original exploratory lab used D2 source revision
`34562a0f7726755dfb9095ac793bf986a984073c` and compared the W32 inputs
and Investigator with public baseline
`26f7de424a45a63a68268dd39bac8da35769696c`. Its distribution
`Emergence_Interpretability_Lab.zip` had SHA-256
`e5e16d9fad60b8ae4227db847267d01eb391d0947dd9cd036f08a532ba1071f8`.
The accompanying [interactive account](Lost_Lineages.html) includes
those earlier experiments. Its W32 arithmetic now includes the second
pass. The following are **earlier results**, outside the new two-origin sweep.

- Across the later 1,024 four-row origins, 289 acquired the tracker. Of
  the 236 with a tracker at the cutoff, 203 had no surviving descendants
  of the first tracker, 19 had relatives without uninterrupted transmission,
  and 14 had kept that original rule continuously.
- On 1,024 fresh continuations of the one selected birth, the edited
  family survived 175 times compared with 49 for the parent copy.
  These continuations share the same starting circumstances.
- In the eight-row study, seven naturally occurring changes from mask
  24 to mask 8 appeared in three populations. All seven continuous lines
  disappeared. Two made a better first different choice on the historical
  encounters. The [eight-row reader](eight/README.md) reproduces the
  rule and genealogy analysis for individual paired populations. It does
  not repeat the prior fresh-future intervention campaigns.

The integrated release includes replay inputs and per-origin digests for
1,536 four-row and 512 eight-row populations. Source census hashes were
checked across both inventories. Only selected D2 populations were rerun
during integration. The W32 full-roster reconstruction is a separate
experiment. No GPU measurements are inferred from the CPU results.

## What would resolve the remaining questions?

1. For 29 W32 cases, search pairs of coordinates for a closed update
   and winner proof or find counterexamples requiring more coordinates.
   Give a new projection family a separate name and test it on held-out
   controllers. Do not redefine the current lower bound after seeing data.
2. Find every opportunity for a candidate rule on fresh independent origins.
   Preserve pre-placement state, parent, timing, competitors, environmental
   inputs and the random streams. Check the original trajectory first.
3. Compare the observed edit, a parent copy, an identity intervention and
   matched alternative timings. Keep physical opportunity, voluntary
   sampling and family persistence separate. Report the proportion of
   all assigned origins with an opportunity as well as conditional effects.
4. Extend to D4 and GPU only with a validated controller-specific adapter
   and evidence of the decision sequence. A finalized summary that omits
   earlier births cannot establish their absence.
