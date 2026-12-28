# A simpler memory circuit was already circulating

At the fork, **14 of 512 agents** had a third memory row computing
B−C, the earlier balance change. The original unaltered challenge
then produced **21 more among 39,812 births** through ordinary
whole-strand inheritance with mutation disabled. All 35 had a positive
gather-minus-rest coefficient on that row. A positive coefficient alone
does not establish which decisions depend on the signal.

This follows the [population-wide rescue](../function/README.md) in
one selected origin, 3957669562. The alternative circuit can sustain
a population in that intervention. Here we examine what natural
inheritance and development could produce in the unaltered history.

## Accessibility depends on the starting pair

A, B and C denote energy readings from newest to oldest. In a circuit
with the first three sensor signs x, y, t and link signs v (first to
second), u (first to third), w (second to third), the last of those
three rows computes tA + (xu + yw)B + xvwC before clipping. This
gives eight signed configurations for B−C. We searched all 729 choices
of signs and cross-checked minima by enumerating physical destinations
at each site. A unit edit changes one physical allele by one, holding
the lengths and mate strand identity fixed. Several edits may affect
one site. These distances allow intermediate states of any fitness.

| Minimum edits to B−C | Marked link targets at the fork |
| ---: | ---: |
| 2 | 20 |
| 3 | 17 |
| 4 | 58 |
| 5 | 21 |
| 6 | 21 |

Each of those 137 targets begins with −A+2B−C. Eliminating the
expressed inputs at sites 22 and 31 is a shortest route in 133.
Another route at sites 10 and 22 is a shortest route in 107. These
counts overlap. Changing site 10 also changes the second row, so
equal third-row polynomials can have different behavioral effects.
Physical clearing can take several point edits in one individual.
A simple circuit can already exist elsewhere in the population.

## Mating changes which variants can appear

| Source of strand pairs | Combinations | B−C |
| --- | ---: | ---: |
| Every pair of distinct fork agents | 523,264 | 12,418 |
| Only adjacent fork agents | 2,852 | 75 |
| Four options at every actual challenge birth | 159,248 | 75 |
| Actual choices at these births | 39,812 | 21 |

The first two rows ignore all mating requirements besides the stated
geometry. Adjacency uses four directions with wraparound. The second
and third rows happen to have identical counts of the target formula.
The underlying pairs are different. The last two rows follow the
changing reproductive population through all 14,400 ticks. Options
include multiplicities from physically equal strands and repeated
parents. The sharp drop in availability cannot on its own establish
selection against B−C.

Under an independent point-edit model with 1/256 per direction and
clipping to ±3, we get 18.13 expected B−C children on the fixed list
of parental pairs with uniform strand choices, or 20.32 fixing the
actual strand choices. The corresponding unmutated expectations are
18.75 and 21. The calculation conditions on unchanged lengths and
applies a single generation of edits only to each actual birth in
isolation. Both estimates include existing B−C combinations that
remain B−C. They are **not counts of novel origins**. The optional
positive-vote subset holds the existing two motor weights fixed.

## Audit

The [protocol](PROTOCOL.md), [fork profiles](data/fork.csv),
[parental combinations](data/births.csv) and [totals](data/results.json)
support the offline check. Each profile is the strand width capped at
three, followed by physical sites 0, 10, 19, 22, 31, 33, 24 and 29.
Missing sites are zero. The observer checked parental contributions at
every birth, the archive digests and the unchanged terminal snapshot in
two CPU builds. Run from this directory with unused temporary paths.

```bash
python3 -BS analyze.py
python3 -BS run.py /tmp/routes-a
python3 -BS run.py /tmp/routes-b --mode alt
python3 -BS analyze.py --inputs /tmp/routes-a /tmp/routes-b
```
