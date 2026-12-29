# A comparator was often possible where no carrier was present

[All worlds](populations.csv) · [Totals and paired table](summary.json) · [Checksums](receipt.json)

At tick 57,600, could a pair of different living organisms produce a child
expressing the [first-two-row directional comparison](../../COMPARATOR.md)
by transmitting one existing private strand each? This retrospective test
covers every [expansion](../expansion/README.md) entrant without a narrow
carrier. A population is **latent** if at least one such pairing could
work before editing. The definition concerns combinations of chromosomes.
It ignores distance, partner eligibility, reproduction and what happens
after the potential birth.

| World counts | Static | Rotating and scattered |
| --- | ---: | ---: |
| Assigned | 2,048 | 2,048 |
| Lost before entry | 1,318 | 1,717 |
| Entrants | 730 | 331 |
| Already carrying the comparison | 65 | 33 |
| Tested entrants without a carrier | 665 | 298 |
| Latent | 415 | 162 |
| No successful pairing | 250 | 136 |

By this definition 415 of 665 and 162 of 298 tested worlds contained
the ingredients. In 406 and 159 of the latent worlds, respectively,
**no individual strand** paired with a blank strand would have expressed
the comparison. Combining contributions mattered in those worlds.

The table below keeps all matched founders. Rows are static and columns
rotating. Among 178 founders entering both arms, 146 had no narrow carrier
in either arm. Of those, 41 were latent in both arms, 49 only in static,
31 only in rotating and 25 in neither.

| Static / rotating | Lost | Carrier | Latent | Absent |
| --- | ---: | ---: | ---: | ---: |
| Lost | 1,165 | 15 | 80 | 58 |
| Carrier | 51 | 0 | 10 | 4 |
| Latent | 313 | 12 | 41 | 49 |
| Absent | 188 | 6 | 31 | 25 |

## How sparse were these combinations?

| Successful strand choices per pair | Static pairs | Rotating pairs |
| --- | ---: | ---: |
| 0 | 86,910,937 | 38,922,386 |
| 1 | 51,201 | 12,620 |
| 2 | 27,188 | 5,522 |
| 3 | 152 | 11 |
| 4 | 3,162 | 439 |

Some pairs had three successful choices, a pattern absent from the
[separate sample of actual matings](../segregation/README.md). Only
81,703 of 86,992,640 static pairs and 18,592 of 38,940,978 rotating pairs
had any successful choice. Individuals repeat across these pairs. The
census does not estimate selection, fertility or a causal effect of the
layout. Geometry and timing changed together.

## Enumeration and replay

The [reader](../../latent.py) checks the original ledgers, all entry
frame digests and the expressed narrow counts. Represent each strand by
its two input alleles, two self-links, forward edge and gather-minus-rest
weight. Preserve allele magnitude before combining. Group identical
unordered pairs of strand signatures. Count distinct individuals within
each group using n(n−1)/2 and cross-group pairs by multiplication. Retain
all four strand choices even if identical. Recheck the first 32 living
slots of every tested world using direct diploid sums and the original
screen, and the complete first tested population in each arm of block
one. These checks cover 738,288 distinct pairs.

The world index follows the [reachable census](../reachable/README.md).
`single` counts strands that work with blank input, `participants` counts
individuals in at least one successful pairing, and `successes` counts
successful choices across all pairs. Untested worlds retain their original
counts and have zero in the pairing columns.

From the repository root, verify the tables with the first two commands.
The remaining commands reuse the private workspace from the [reachable
replay](../reachable/README.md#replay) and require no simulation.

```bash
set -e
p=examples.research.duet.d4.latent
d=examples/research/duet/d4/data/latent
python3 -BS -m "$p" verify "$d"
python3 -BS -m unittest examples.research.duet.d4.test_latent
for b in b{01..16}; do
    python3 -BS -m "$p" "$b" "$w" "$w/latent"
done
python3 -BS -m "$p" pool "$w" "$w/latent"
for f in populations.csv summary.json receipt.json; do
    cmp "$d/$f" "$w/latent/aggregate/$f"
done
```
