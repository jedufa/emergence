# Can the two changes fit on existing strands?

27 December 2026. Refinement of [the first-stage protocol](../HEREDITARY_PLAN.md)
after inspecting the original state and before testing edits. Use only
seed 4082144908 at 57,600, uncompressed SHA-256
`abd39bf5f4a7ebd30e2951685c7ebb69e1ffbac1539fd6e517c56326fcdd6c94`.
Check all 512 records. Report the 191 joint carriers and one gap-only
carrier separately. No selection using future fitness.

## Pre-edit observation

All 192 have the same signed first three rows in order. With latest
reading A, then B, then C, these compute A, A−B and A−C in the
unclipped range. The last two have negative rest-minus-gather weight
in the joint carriers. Later units use row 2 in 186 carriers. All row
numbers start at zero. Inspecting this state motivated these tests.

## Tests fixed before the screen

* Enumerate each legal replacement at one physical address on either
  homolog and every pair of unit steps at distinct addresses (including
  opposite homologs). A two-step move at a single address is already in
  the first search. Include silent positions. Count the number of exact
  joint reversal matches across all seven motor scores on all mature
  probes. A single counterexample excludes a candidate. This is not a
  general minimum edit distance search.
* For the interval I, clear both input 2 and edge 0→2 on both copies.
  Row 2 then reads the previous row 1. For R negate every motor allele
  of row 1, for N set them to zero, only in joint carriers. Test I, R,
  N, IR and IN. Also test IR with downstream compensation where possible.
  For every i > 2 replace the expressed sign of 1→i by the sum of
  its original sign and that of 2→i. Reject magnitudes above one.
  Choose the least L1 cost feasible dosage, then lexicographic allele
  pair, never extending a strand. Test another IR encoding by negating
  row 1 inputs and all outgoing edges instead of its motors (same
  uncorrected interval). Include unchanged controls and a matched
  perturbation moving the IR step cost on each copy to silent rank,
  reverse and self edges in address order, farthest boundary first
  with negative ties. Report infeasibility.
* For each named encoding compare with its own intended intervention
  and with joint reversal. Evaluate the original clipped recurrence,
  all seven contributions per unit and their sums. Count mismatches,
  maximum absolute motor error and side effects outside rows 1 and 2.
  Measure changed physical sites and unit steps per homolog. Record
  edits by identity. No score override in an edited controller.
* Mature grid in latest-first order (A,B,C,B,B,B). Use all 125 triples
  in {1,26,30,34,1023}³ and eight alternating or flat six-step
  histories, (x,y,x,y,x,y) for (x,y) in (1,1023), (1023,1), (1023,1023),
  (30,30), (26,34), (34,26), (1,1), (1023,30). Retain repeated flat
  probes. Separate clipping stress set {1,1023,1024,32767}³ with the
  same B suffix, actual available history, and early histories (),
  (30), (26,30), (34,30). The imposed intervention is off before three
  observations. An inherited change has no such age gate. Probe equality
  is not proof of universal equivalence.

Preserve all failures. The dynamic protocol must be committed separately.
