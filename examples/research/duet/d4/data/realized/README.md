# Two populations produced a comparator without mutation

[Plan](../../realized.md) · [World counts](worlds.csv) · [Totals](summary.json) · [Checksums](receipt.json)

Of 2,048 rapid rotating and scattered expansion worlds, 1,717 disappeared
before challenge. Of 331 entrants, 33 already had a carrier of the
[first-two-row directional comparison](../../COMPARATOR.md). Replay all
298 remaining entrants. Each produced offspring. All went extinct before
14,400 further ticks.

| At entry | Worlds | Births | Matings allowing a carrier | Worlds with such a mating | Carrier births |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Compatible pair present](../latent/README.md) | 162 | 67,080 | 10 | 5 | 2 |
| No compatible pair | 136 | 60,082 | 0 | 0 | 0 |

Only five of 36,080 matings between original members of the 162 compatible
populations could have produced a carrier. Five more opportunities arose
in matings involving descendants. Across the ten opportunities, six had
one successful draw out of four and four had two. These are counts along
realized histories. Parents can recur and earlier draws change later
mating opportunities.

Two different populations each produced one carrier, in each case on
the first possible mating. One population had a carrier on challenge
ticks 58–63 from a pair of entry parents, the other on ticks 294–421
from a mating involving at least one descendant. Both comparisons arose
by transmitting existing strands from distinct entry owners. Neither
required editing or duplication. Neither carrier reproduced. Those 134
carrier decisions account for a small fraction of 37,609,624 challenge
decisions. Structural expression alone cannot establish that a specific
choice changed or that the comparison helped. This exploratory census
has no static control and cannot explain the rarity of compatible matings.

## How to read the table

The world index is zero-based within a block, as in the
[entry census](../latent/README.md). All times are one-based completed
challenge ticks, zero if absent. `choices0` through `choices4` partition
matings of two noncarriers by how many of the four parental strand draws
would have produced a carrier. `possible` counts those matings with any
successful draw, and `choices` counts all their successful draws.
`entry_pairs`, `entry_possible` and `entry_acquired` restrict matings,
opportunities and actual carrier births to two members of the entry
roster. `carriers` counts carrier births, split by number of carrier
parents into `from_zero`, `from_one` and `from_two`. `same_owner` counts
carrier births whose two inherited strands trace to one entry individual.
`reproducers` counts distinct carriers producing any offspring.
`present`, `longest` and `runs` measure occupied ticks, longest continuous
presence and number of continuous intervals. `terminal` counts living
carriers after the last tick.

## Checks and replay

The [native observer](../../realized.cpp) restores each sealed checkpoint,
checks actual strand copies and records births, deaths and carrier counts
privately. Two CPU builds agree on the complete event records and match
the original physical counters, boundary frames, histories and final
checkpoint. The [independent reader](../../realized.py) reconstructs the
roster, every strand draw and every carrier class from entry alleles and
event order. The public verifier checks the published joins, arithmetic,
source identities and checksums. Reconstructing the private records
requires the archived or regenerated native studies.

From the repository root, run the first two Python commands for offline
checks. For a full replay use the private `w` workspace in the
[expansion reconstruction instructions](../reachable/README.md#replay).
The working directory `$w/realized` must be fresh. Binary and dependency
checksums in the receipt can vary with the build environment.

```bash
set -e
p=examples.research.duet.d4.realized
d=examples/research/duet/d4/data/realized
python3 -BS -m "$p" verify "$d"
python3 -BS -m unittest examples.research.duet.d4.test_realized
python3 -BS -m "$p" build "$w/realized"
for b in b{01..16}; do
    python3 -BS -m "$p" run "$w" "$w/realized" "$b" --jobs 2
done
python3 -BS -m "$p" pool "$w/realized"
for f in worlds.csv summary.json; do
    cmp "$d/$f" "$w/realized/aggregate/$f"
done
```
