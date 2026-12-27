# Keeping the memory strand intact gave no detectable survival advantage

**Whole and Rows each survived 50 of 972 new food challenges entered.**
They survived together on 48, each alone on two, and both died on 920.
Despite more than a million new strand combinations under Rows,
the survival contrast was sparse. This study has little power to
rule out small or context-specific effects.

[Five isolated transfers](pivot/README.md) could change individual
replays from survival to extinction or back. One required two
coefficients together to change the first choice. The two retained
values had appeared four transmissions apart. None of the five
survival differences passed its planned test on 16 further fields.

## What changed

We used [all 1,024 random-policy starts](data/origins.csv) from the
[earlier experiment](../origin_link/no_new/README.md). These populations
had received a temporary opening for gatherers to mate. At step 57,600,
243 were still alive. We kept each exact population, circuit, past
input, working state and world. We increased food risk, charged each
agent personally for memory width and stopped all new mutations for
14,400 further steps. Native inheritance continued as before.

Under Whole, each parent transmitted one intact memory strand. The
other arms could take shared rows after row zero from that parent's
other strand. Rare did so independently with probability 1/8, Rows
with probability 1/2. Block used a single 1/2 draw for all eligible
rows in a transmission. Length stayed with the original strand,
including any unshared tail. A packet included its sensor, motor
weights and both directions of links to lower indices. This preserves
a specific physical group. It need not preserve an entire computation.

## Outcomes

Each entrant ran once on the original food field and on four new
fields. Counts in the first two numeric columns are living populations
at 72,000. The last two columns sum activity across the new fields.

| Rule | Original, 243 entered | New, 972 entered | Elapsed steps | Births |
| --- | ---: | ---: | ---: | ---: |
| Whole | 12 | 50 | 1,561,670 | 2,393,590 |
| Rare | 13 | 49 | 1,541,906 | 2,344,326 |
| Rows | 11 | 50 | 1,568,394 | 2,370,762 |
| Block | 12 | 48 | 1,534,057 | 2,328,641 |

The [plan](PLAN.md) compares **one total per founder** over its four
new fields. The 781 earlier failures contribute paired zeros. The two
opposite survival differences from founder 3864435382 cancel in its
total. The two other discordant fields favor different founders and
different arms. That is why only two founders enter the sign test for
Whole against Rows.

| First arm vs Rows | Outcome | First higher | Rows higher | Ties | Net first minus Rows | Two-sided p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Whole | Survival | 1 | 1 | 1,022 | 0 | 1 |
| Whole | Steps | 106 | 110 | 808 | −6,724 | 0.8383 |
| Whole | Births | 102 | 123 | 799 | +22,828 | 0.1823 |
| Block | Survival | 1 | 3 | 1,020 | −2 | 0.625 |
| Block | Steps | 76 | 85 | 863 | −34,337 | 0.5285 |
| Block | Births | 87 | 84 | 853 | −42,121 | 0.8785 |

All six [adjusted probabilities](data/tests.csv) are 1. Signs and net
totals can differ because sign tests weight each untied founder
equally regardless of magnitude. Rare and the original fields are
descriptive. Longer runs can also mean slower extinction.

## The transmission rule made a substantial difference to circuits

These [counts on new fields](data/summary.csv) are observations along
the resulting histories. Different populations supplied different
numbers of births. Switching can copy identical values or reproduce
the opposite strand exactly. A mosaic differs from both of the parent's
strand alternatives.

| Rule | Switched rows | Physically changed rows | Mosaic strands | Children with changed circuits | Sampled decisions on those children | Different actions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rare | 1,775,172 | 621,656 | 463,424 | 494,785 | 4,149,808 | 136,131 |
| Rows | 7,312,311 | 2,371,178 | 1,201,772 | 1,238,894 | 10,322,857 | 467,018 |
| Block | 6,939,106 | 2,239,849 | 413,419 | 693,727 | 5,785,600 | 350,386 |

For each sampled choice we privately replayed the unswitched child
of the same parents at the same birth on its actual personal history.
Under Rows, 438,795 comparisons changed whether to gather. These
measure effects given the observed inputs. They do not measure how
the unswitched child would have lived, or whether the change helped.

## Checks and scope

The ordinary original-field controls matched all 280 earlier entered
windows and all 12 recorded surviving endpoints. Silent substitutions
changed 1,264,034 inactive physical values across 240 original fields.
All original Silent arms matched Whole on native terminal bytes and
non-genetic outcomes. An [alternate packet implementation](data/checks.csv)
matched all 21 branches of each of the five designated entrants.
The two-build agreement shares the same world engine.

The experiment compares rules imposed **after** development under
ordinary inheritance. It cannot say which rule would facilitate the
initial discovery of a circuit over generations, or whether a lineage
would evolve to protect particular combinations.

[Table definitions](TABLES.md) · [Records and digests](data/records.json)
· [Reproduction and interruption history](REPLAY.md)
· [Selected births and new food challenges](pivot/README.md)
