# Two noncarriers could produce a comparator by pairing existing strands

[Choices](choices.csv) · [Development](development.csv) · [Timing and totals](summary.json) · [Checksums](receipt.json)

This retrospective check uses the [three selected histories](../origins/README.md).
For every observed mating in which neither parent expressed the directional
[first-two-row comparison](../../COMPARATOR.md), enumerate all four pairs
of private strands, one strand per parent. Count the choices that express
the comparison **before** mutation, size changes and duplication. Even
identical strands occupy separate positions in the draw. Keep matings
where no pairing could work and those where the child was a noncarrier.

| Directional choices out of four | Discovery | Block five | Block nine |
| --- | ---: | ---: | ---: |
| 0 | 82,942 | 92,959 | 119,536 |
| 1 | 3,256 | 2,283 | 2,095 |
| 2 | 1,161 | 870 | 1,246 |
| 3 | 0 | 0 | 0 |
| 4 | 17 | 8 | 7 |
| All matings of two noncarriers | 87,376 | 96,120 | 122,884 |

In 32 matings, **every** pairing expressed the comparison even though
neither parent did. All four combinations can bring complementary private
inputs together. Three successful choices are also possible in a synthetic
example covered by the tests.

## Transmission and editing

For each observed mating with k successful combinations, the equal-draw
expectation is k/4. The table sums these values. The observed draw is
evaluated on the two parental strands as transmitted, before editing.
Gains and losses are relative to that draw.

| Count | Discovery | Block five | Block nine |
| --- | ---: | ---: | ---: |
| At least one successful choice | 4,434 | 3,161 | 3,348 |
| Available but no successful choice drawn | 3,068 | 2,151 | 2,142 |
| Expected successful draws | 1,411.50 | 1,013.75 | 1,153.75 |
| Observed successful draws | 1,366 | 1,010 | 1,206 |
| Gained through editing | 40 | 39 | 38 |
| Lost through editing | 49 | 48 | 57 |
| Actual directional children | 1,357 | 1,001 | 1,187 |

## First appearance

| First completed tick | Discovery | Block five | Block nine |
| --- | ---: | ---: | ---: |
| A successful choice existed in an observed mating | 12,611 | 4,293 | 5,424 |
| A successful choice was drawn | 12,631 | 6,987 | 5,424 |
| Actual carrier birth | 12,631 | 6,091 | 1,779 |

The first discovery carrier appeared 20 ticks after the first opportunity.
In block five, editing produced a carrier after the first opportunity but
before the first successful draw. In block nine, editing produced a carrier
3,645 ticks before the first opportunity among observed noncarrier
matings. These comparisons do not survey every potential mating in the
population. They also leave all subsequent observed matings fixed, even
though different children could have changed those opportunities. Shared
descent and selection of the histories further limit inference. The
equal-draw comparison is descriptive and measures neither fitness nor
statistical evidence for biased inheritance.

## Checks and replay

The [independent reader](../../segregation.py) verified the alternate CPU
trace hashes, recomputed parental and child expression, regenerated the two
choice bits from Philox for every eligible mating and checked the counts
against the original parent tables. Times count completed updates. Zero
in a timing column denotes no occurrence.

Run these commands from the repository root. The final commands reuse the
private directory from the [origins replay](../origins/README.md#verification)
and require no additional simulation.

```sh
python3 -BS -m examples.research.duet.d4.segregation --verify examples/research/duet/d4/data/segregation
python3 -BS -m unittest examples.research.duet.d4.test_segregation
python3 -BS -m examples.research.duet.d4.segregation "$w/origins" "$w/segregation"
for f in choices.csv development.csv summary.json; do
    cmp "examples/research/duet/d4/data/segregation/$f" "$w/segregation/$f"
done
```

Source receipts include native build identities. Rebuilds can differ in
those identities while their traces and all counts match.
