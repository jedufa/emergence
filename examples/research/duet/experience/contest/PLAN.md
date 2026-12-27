# Do memory-bearing chromosomes spread when rare?

The [single-reading study](../memory/ACQUIRED.md) observed many carriers in successful populations. Here competition starts with a minority in an otherwise ordinary population. Introduce the actual evolved circuit chromosomes on a common native background. No external switch assigns behavior to offspring. A label travels on each intact chromosome, and both copies participate in the ordinary sum before expression. Thus a single inherited copy need not act like a pair.

## Development and selection

We used [pilot.py](pilot.py) on the same four development sources and hosts as the [memory screens](../memory/PLAN.md). We compared circuit-only and entire-genome transfer at risk 0, 128, 224 and 384 with eight-tick hazard blocks, plus 224 with independent risk every tick. Pure blank recipients failed in all eight severe 384 tests. At 224 with ancestral native policies, both isolated populations survived in all four eight-tick tests. In the mixture, evolved copies rose from 6.25% to 59.3% on average. With a one-tick hazard the corresponding mean was 1.3%. These four origins helped us choose the problem. A replay of development origin zero also checked the new conditions.

## Origin and recipient design

Use [spread.py](spread.py), [spread.cpp](spread.cpp) and [contest.hpp](contest.hpp). Work from this directory and run `python spread.py spread.csv --acquire acquire.csv --jobs 2 > spread-effects.csv`. Use `--score-only` for an existing panel. Check the original [acquisition file hash](../memory/duration.py) before selecting donors.

Take **all 80** surviving source populations from the [ranked protocol](../memory/PLAN.md) at 14,400 ticks. Recreate each from its original seed. Exclude only the 16 absent sources, never filter on prior host performance or on a frequency threshold. Use fresh host 1320000121 + 2371i for each original zero-based index i. Sample whole diploid circuit pairs by the usual transfer mapping to 256 ordinary native W32 founders, with no inherited internal state. Every recipient has native founding policy and traits. Keep both mutation switches off. Retain the usual matings and linked circuit inheritance. Each parent pays 15, newborn credit is 30, eligibility 31, symmetric jungle and divisor-four waste exchange. Run 3,600 ticks at risk 224/1,024 with site persistence of one, eight and 32 ticks. One redraws risk independently each tick. The block length changes dependence, without fixing realized exposure.

In every host rank founders once by an independent counter draw. Tag the specified copies at the first self connection, which cannot be expressed because rank must increase strictly along a link. No mutation can rewrite the tag. A copy can be evolved, blank (all functional weights zero) or severed (both off-diagonal link loci set to zero with every other functional locus retained). Removing a link can create a persistent output and alter both state and action. This is a chromosome lesion, distinct from the earlier readout intervention. A heterozygote expresses the usual combined circuit. In particular either homolog can supply a rank or link.

| Arm | Marked copies | Unmarked copies |
| --- | --- | --- |
| rare | Evolved, both in 16 founders | Blank |
| single | Evolved, one randomly selected in 32 founders | Blank |
| equal | Evolved, both in 128 founders | Blank |
| reverse | Blank, both in 16 founders | Evolved |
| linked | Evolved, both in 16 founders | Severed |

For each row also run an inert marker case with identical founder positions, copy labels and unmarked chromosomes. Replace the marked type by the resident type. The three inert all-blank cases must agree on every byte of native state at each endpoint. Count living organisms, carriers, copies, individuals with two marked copies, and classified comparison carriers, including those with one or two marks. Record at entry, 600, 1,800 and 3,600 ticks. Keep all 80 starts in every comparison with terminal frequency equal to marked copies divided by twice live population, zero at extinction. Repeat only technical failures on identical inputs.

## Inference

Use the paired bootstrap over 80 whole origins with 20,000 common resamples, NumPy seed 132336, and two-sided Bonferroni percentile limits at 0.025/22 and its complement. Record all 22 effects, intervals, wins, ties and losses.

* For rare at each of the three durations and for single, reverse and linked at eight, compare terminal frequency minus the start of 1/16, terminal frequency minus its inert marker and terminal copies minus the marker. Only call a finite-horizon invasion advantage when all three lower bounds exceed zero. Use all three upper bounds below zero for disadvantage.
* Compare terminal frequency minus its inert marker in equal at duration eight.
* Compare that same marker-adjusted frequency in rare between eight and one and between 32 and eight. Compare single minus rare at eight on the same scale.

Report survival, retention and fixation alongside each result. If survival differs, inspect joint survivors descriptively before interpreting as within-population selection. Differences between single and rare combine initial dosage, number of founding carriers and placement. Avoid claims of general dominance or long-run fixation. Neither births nor turnover alone determine an invasion.
