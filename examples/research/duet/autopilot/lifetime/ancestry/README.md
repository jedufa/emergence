# How many generations fit in 57,600 ticks?

The 16 historical worlds that reached the challenge each held 512 living
members. **Within each world, all 512 traced back to the same set of only
2 to 12 of its original 256 founders.** By tick 512 the 17 histories already
had just 4 to 14 founders with living descendants. A large census can hide
a narrow pedigree. This measures genealogical ancestry, which can remain
shared even after particular alleles disappear.

The table gives the median across worlds of each world's member median,
with the range of those medians in parentheses. All 17 [fixed histories](PLAN.md)
count once in the last row, including those that died.

| Cohort | Worlds | Shortest path | Longest path |
| --- | ---: | ---: | ---: |
| Tick 512 | 17 | 3 (1–4) | 5 (2–12) |
| Tick 57,600 | 16 | 196 (188–213) | 744 (664–885) |
| Last living tick before extinction | 16 | 197 (1–215) | 747 (2–886) |
| Tick 72,000 | 1 | 266 | 1,086 |
| Final living sample per world | 17 | 198 (1–266) | 751 (2–1,086) |

The early loss was last alive at tick 654. The other 15 losses occurred
during the challenge. Each of the 16 extinct worlds had one member at its
last living tick. The single survivor, 2937091394, gained **43,746 births
during the mutation freeze**. Its median shortest and longest paths went
from 213 and 861 to 266 and 1,086. Its controller point-change count
remained 89,500. More generations can pass without new mutation.

These fixtures were selected for [restart coverage](../durable/README.md).
They cannot estimate typical survival, effective population size or
cumulative adaptation.

## A member with two very different paths

At tick 57,600, [the first historical D5 entrant](../durable/PLAN.md)
had seen 163,548 births. Its lowest living UID, **162787** in world
2936007318, was born at completed tick 57,193 and had lived 407 ticks.
Tracing both parents back through every birth gave this one member a
shortest path of **188 generations** and a longest of **712**.

| One path to UID 162787 | Shortest | Longest |
| --- | ---: | ---: |
| Starting founder UID | 152 | 23 |
| Parent-to-child transmissions | 188 | 712 |
| Mean ticks per transmission to birth | 304.2 | 80.3 |
| Controller sites exposed to point mutation | 2,022 | 7,316 |
| Realized controller point changes | 20 | 61 |

Both paths span the same 57,193 ticks to birth. The ratios describe
the selected chains in this pedigree. They cannot convert ticks into
generations for other agents or worlds. A link means the child had
that parent. Recombination and the choice of strand at later births
mean the link alone cannot establish that a specific allele persisted.

## Counting rules

The [plan](PLAN.md) fixes the archived histories and the illustrated
member before measurement. Each of the 256 individual founders of a
world starts at depth zero. For parents A and B the child receives

- shortest depth `1 + min(shortest[A], shortest[B])`
- longest depth `1 + max(longest[A], longest[B])`

For each extremum we trace one path, choosing the parent with lower UID
on a tie. A birth on that path contributes one parental transmission.
Each birth in the whole world contributes two. A member can appear in
many descendants' paths. Founder reach uses the union of both parents'
founder sets and counts each ancestor only once per living descendant.
Coverage includes all 256 initial UIDs, including zeros. Quartiles use
integer nearest ranks, so the median of an even cohort is its lower middle
observation. Empty cohorts have blank depth fields.

- [worlds.csv](worlds.csv) has one row per world and observation, with
  cumulative counts, member depth distributions and founder coverage.
  `founders_per_member` counts distinct ancestral UIDs for each living
  member. `members_per_founder` counts distinct living descendants per
  initial UID, with each founder counted as itself at tick zero.
- [paths.csv](paths.csv) sums the chosen paths over living members, separately
  for shortest and longest. Shared edges contribute once per path. The
  recorded ages plus ticks to birth equal sample tick times cohort size.
- [results.json](results.json) contains the example, between-world
  summaries, input and table digests, and a digest of every member's path
  counts. Each founding world contributes one observation at each reached
  stage. `final_live` gives one observation per world, combining the last
  living cohorts before loss with the full endpoint where reached. These
  samples need not be the same age.

## Transmission and mutation counts

Every parent supplies one native copy with 128 linked loci and one
variable-width controller strand. `mutation_enabled` counts transmissions
during development. The challenge continues inheritance with mutation
frozen. `native_targets` counts eligible native loci and `native_hits`
counts threshold hits, including draws clipped at a bound.

A controller strand of width `n` has `n*(n+9)` physical loci immediately
before editing. `donor_loci` includes those on frozen transmissions.
`point_targets` counts only mutation-enabled physical loci. A private
replay on the donor copy counts actual `point_changes` before size editing,
including changed sites later deleted. `additions` and `deletions` count
width changes. `eligible_duplications` counts additions from positive width
when the opposite copy fits within the previous width, following the
[historical rule](../../../experience/duplication/spare.hpp). Silent size
controls are separate from physical controller loci. These are counts of
opportunities and changes. Their fitness effects were not tested.

## Verification and reproduction

[depth.cpp](depth.cpp) carries depths in live slots and checks the UID
on each parent lookup. It saves the roster before the terminal transition
and checks every member against the final death events. The last living
sample is one tick before extinction, when counts of births and mutations
already have their final values. [pedigree.py](pedigree.py) independently
reconstructs depths from the chronological UID graph and checks all
sampled members. The normal branch retains its original fee switch,
pressure change and mutation freeze.

The two historical CPU builds matched on all 83 world samples and 27,778
member-path records. Each reproduced the archived opening, entry, terminal
and private-history hashes, and the D5 ordered parent transcripts for
2,711,151 births. The two builds replay the same histories. They do not
increase the independent sample size.

For a separate check, I took living UIDs from the archived-format frames
and propagated each member's identity backwards to both parents in reverse
birth order. At challenge entry all 512 members in 2936040504 reached
founders 24 and 57 only. The first entrant reached 11 founders. In
2937091394 every member at entry and at the full endpoint reached the
same four founders. Reversing the traversal from UID 162787 also confirmed
its 188 and 712 extremal distances. Multiple founders tied at each extreme.

Run from the repository root using a private scratch directory outside
the checkout. The default compares both builds with the checked-in
tables. `--smoke` selects only the early loss and first entrant. Optional
`--members` writes every individual path's counters to a new private CSV.
The driver removes temporary native images and transcripts.

```sh
python3 -BS -m examples.research.duet.autopilot.lifetime.ancestry.run --work /path/to/disk
python3 -BS -m unittest examples.research.duet.autopilot.lifetime.ancestry.test_ancestry
```
