# The first comparator carriers left no continuous carrier line at entry

[Study](../../origins.md) · [Birth classes](parents.csv) · [Development](development.csv) · [Ancestry](ancestry.csv) · [Totals](summary.json) · [Checksums](receipt.json)

In each [selected population](../../focal.md), later carriers repeatedly
arose from two parents that did not express the directional comparison.
None of the first carriers linked to a living carrier at tick 57,600 by a
chain of carrier parents and children. In discovery, carriers nevertheless
remained present continuously from the first appearance.

| Developmental event | Discovery | Block five | Block nine |
| --- | ---: | ---: | ---: |
| First directional birth | 12,631 | 6,091 | 1,779 |
| Disappearances after first birth | 0 | 2 | 9 |
| Continuous presence from tick | 12,631 | 11,902 | 10,863 |
| First 10% of living population | 14,903 | 15,570 | 15,657 |
| First 25% | 19,603 | 27,370 | 36,790 |
| First 50% | 31,687 | 31,116 | 45,023 |
| Carriers at entry, out of 512 | 317 | 434 | 229 |

Ticks count completed updates. A threshold can be crossed temporarily.
The first count of 50% in block nine fell to 45% by entry.

## How the phenotype reappeared

A carrier has the original [directional first-two-row comparison](../../COMPARATOR.md).
Each child receives one private strand per parent. We classified their
combination before editing, after ordinary point and size changes, and
after the duplication hook. The first discovery carrier already expressed
the comparison from the unedited pair. In the two expansion cases the
first carrier required editing. In all three populations most acquisitions
from noncarriers were already possible with the two strands actually drawn.

| Birth or inheritance count | Discovery | Block five | Block nine |
| --- | ---: | ---: | ---: |
| All births | 173,748 | 173,928 | 170,168 |
| Carrier births | 67,063 | 62,750 | 32,237 |
| From two noncarriers | 1,357 | 1,001 | 1,187 |
| Of those, expressed before editing | 1,317 | 962 | 1,149 |
| Noncarrier children with at least one carrier parent | 20,666 | 16,059 | 16,234 |
| Of those, with two carrier parents | 5,191 | 4,161 | 3,047 |
| Acquisitions with a carrier path to entry | 113 | 78 | 64 |
| Earliest such acquisition, tick | 21,491 | 11,992 | 10,863 |

In [parents.csv](parents.csv), 0 denotes no first-two-row subtraction,
1 a subtraction without the directional weight, and 2 a carrier. Parent
classes are sorted within each pair. The transmission column includes
cases where editing then removed expression. Birth counts share ancestry,
population history and mating opportunities.

## Following chromosomes separately

A carrier parent can pass a strand that lacks the relevant row. We also
traced each actual transmitted strand backwards from entry carriers to the
growth that most recently added row one, the second private row. This
path can pass through noncarriers and accumulate mutations.

| Row-one ancestry of entry carriers | Discovery | Block five | Block nine |
| --- | ---: | ---: | ---: |
| Strands containing row one | 512 | 815 | 377 |
| Distinct growth events | 4 | 4 | 14 |
| Growth events using duplication | 2 | 1 | 4 |
| Strands descended from those duplications | 510 | 783 | 338 |

The duplication hook never directly gained or lost a directional
comparison. A copied second row starts without a motor output. Its
later descendants can differ. The high frequency of these lines cannot
establish a benefit of duplication without a counterfactual. None of the
entry strands traced back to the first carrier with both leading rows
unchanged. Continuous carrier paths and private chromosome transmission
are different forms of ancestry. Neither establishes the causal source
of a phenotype.

## Verification

Two CPU builds agreed on all 517,844 birth records, deaths, and live
counts. The replay matched the original native prefixes, entry frames
and histories and every 2,400-tick census. Python checked all child
phenotypes and entry strand prefixes. It re-derived 562 parental draws,
leading mutation sites, size edits and copy sources from the random
counters, including each first class combination. A separate reverse
traversal of the alternate tape agreed on the carrier root counts, their
first and last ticks, growth counts and duplicated strand totals.

Run at the repository root with a fresh external workspace. Only the
first two commands are needed to verify the published aggregates.

```sh
python3 -BS -m examples.research.duet.d4.origins --verify examples/research/duet/d4/data/origins
python3 -BS -m unittest examples.research.duet.d4.test_origins
w=$(mktemp -d)
python3 -BS -m examples.research.duet.d4.origins "$w/origins"
for file in parents.csv ancestry.csv development.csv summary.json; do
    cmp "examples/research/duet/d4/data/origins/$file" "$w/origins/aggregate/$file"
done
```
