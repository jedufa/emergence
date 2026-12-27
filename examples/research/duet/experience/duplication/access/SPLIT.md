# New distinctions hidden by the old signs

The [earlier assay](README.md) counted responses different from any
single old unit. Here a stronger test requires two histories with
identical signs across **every** old memory unit but different signs
on the new one. Since memory feeds the action scores through those
signs, no reweighting of old outputs alone could distinguish that pair.
Other native features can differ between the histories.

We tested all 729 sequences per grid. Each fraction averages over a
single signed edit of the new sensory or incoming coefficients with a
motor enabled. Results weight each of the 209 origin populations equally.

| Energy levels | Required distinction | Blank | Copy | Random signs | Random positions and signs |
| --- | --- | ---: | ---: | ---: | ---: |
| 1, 16, 31 | Any | 2.87% | 8.45% | 8.67% | 8.94% |
| 1, 16, 31 | Same newest two | 2.87% | 4.47% | 4.60% | 5.80% |
| 1, 16, 31 | Only third differs, newest two tied | 2.39% | 2.83% | 2.80% | 4.13% |
| 20, 21, 22 | Any | 2.33% | 6.21% | 5.96% | 5.52% |
| 20, 21, 22 | Same newest two | 2.33% | 2.36% | 2.00% | 2.48% |
| 20, 21, 22 | Only third differs, newest two tied | 1.97% | 1.85% | 1.55% | 1.98% |
| 1, 2, 31 | Any | 2.87% | 8.42% | 8.65% | 8.93% |
| 1, 2, 31 | Same newest two | 2.86% | 4.31% | 4.47% | 5.75% |
| 1, 2, 31 | Only third differs, newest two tied | 2.20% | 2.96% | 3.01% | 4.13% |

The random positions control keeps the number of nonzero incoming
coefficients fixed. It includes the sensor among the possible positions.
Copy outperformed blank for any new distinction in 209, 198 and 209
origins respectively. Random positions outperformed copy on the
same-newest-two test in **186, 145 and 187** origins. On the first grid
copy won against random positions in 159 populations on the broader
test but had a smaller mean. Some losses were large. The narrower grid
even reversed the mean copy advantage over blank for third-only tie
distinctions. Neither exact copying nor rearrangement always wins.

## How this can happen

An [actual archived controller](witnesses.json) had two units reading
−A and B, where A is newest, B second and C third. At positive energies
the output signs were always negative and positive. The internal values
still varied. Duplicating the first unit and giving the spare a positive
connection from the second yields C−A. That unit distinguishes two
histories beginning 1,1,1 and 1,1,16 while both old signs stay fixed.
A second archived controller offered a third-reading distinction even
with blank growth. One new edge delayed an already computed difference.

The data support giving evolution access to new connections as well
as copies. They provide no estimate of the survival value of either.

## Reproduction

Run `node examples/research/duet/experience/duplication/access/split.mjs`.
The [implementation](split.mjs) independently recomputes all three
earlier novelty fractions on the first grid, verifies nested tests
and checks 18,924 direct history evaluations against the coefficient
calculation. All three analyses and their byte comparisons were run
in JavaScript. The filesystem replay later passed under Node.js 24.24.0.

| Grid | Origin table | Comparisons |
| --- | --- | --- |
| 1,16,31 | [Population rates](panel_1_16_31.csv) | [All controls](tests_1_16_31.csv) |
| 20,21,22 | [Population rates](panel_20_21_22.csv) | [All controls](tests_20_21_22.csv) |
| 1,2,31 | [Population rates](panel_1_2_31.csv) | [All controls](tests_1_2_31.csv) |

See the [comparison plan](SPLIT_PLAN.md) and [input digests](inputs.json).
The weak column repeats the preceding single-row response criterion.
Motor-only counts a new distinction after enabling a motor without
an incoming edit. Values within 1e−10 are counted as ties.
