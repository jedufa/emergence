# A duplicate can carry its own correction

If a copy takes part of the template's output, deleting that copy
later can leave the original weakened. There is a simple alternative.
Leave the old alleles alone. Store the template index and output
vector t with the added row. Give it a contribution of

```text
t × (sign of duplicate state − sign of template state)
```

This correction gives the same result as moving t off the template
and onto the duplicate while both are present. Deleting the new
row also deletes its subtraction. The original weights remain intact.

If the spare stores its own fixed input signs, the two states can
diverge when a new partner changes the template. Instead the spare
can read the current template's signed coefficients plus inherited
deviations, initially zero. It still has its own hidden state. An
edit can make the duplicate different later. This requires an intact
reference to an earlier unit. The reference and subtraction are new
engine work and should be counted in any comparison of costs.

## Controlled crosses

Actual phased parental strands were absent from the source graph
census. We decomposed every sum in two legal ways, one balanced
and one deliberately extreme. We sampled 128 within-population pairs
per origin, with replacement. All four combinations of transmitted
strands were tested. A partner could have at most the focal width.
For each allocation and input grid there were **107,008 constructed
crosses** from 209 origins and 5,120 from ten selected descendants.
They reuse 26,752 and 1,280 sampled pairs respectively. Earlier pairs
included 103 draws of the exact same individual and 7,347 empty
partners. Later pairs included 11 and zero. These are artificial
crosses, independent of actual mate selection.

### Fraction of source crosses changing a score contrast on at least one history

Each result compares to the same constructed child without an extra
row. The grid contains 729 histories using balances 1,16,31.

| Spare encoding | Paired, balanced | Deleted, balanced | Paired, extreme | Deleted, extreme |
| --- | ---: | ---: | ---: | ---: |
| Fixed inputs, weights moved | 4.70% | 15.05% | 22.05% | 28.78% |
| Relative inputs, weights moved | 0% | 15.05% | 0% | 28.78% |
| Fixed inputs, correction | 4.70% | 0% | 22.05% | 0% |
| Relative inputs, correction | 0% | 0% | 0% | 0% |

The zeroes follow algebraically. The implementation checks the
reduced calculation against explicit seven-channel score sums.
Neither protection requires recognizing a useful action. Neither
protects a now-different computation if an adapted copy is lost.
Changed votes need not be harmful. The large shift between the two
allocations rules out treating either percentage as a measured rate
under ordinary mating.

### Can it still change after one edit?

We separately counted one signed step on the spare's sensor,
incoming or motor positions. A hit makes the memory score contrast
distinguish histories that shared every old sign. Already separated
cases receive zero. These are proposal fractions on fixed backgrounds.

| Grid | Allocation | Fixed inputs | Relative inputs |
| --- | --- | ---: | ---: |
| 1,16,31 | Balanced | 1.2335% | 1.2310% |
| 1,16,31 | Extreme | 1.9345% | 1.6766% |
| 100,500,900 | Balanced | 1.2340% | 1.2315% |
| 100,500,900 | Extreme | 1.9455% | 1.6763% |

The paired input convention changes which one-step opportunities
remain. The relative version sacrifices some spontaneous variation.
On the balanced low grid roughly 0.56% of fixed-input crosses
already separated old sign classes, versus zero for relative inputs.
A physical transfer and a correction have the same hit indicator in
this test. Even when a motor is edited, the old sign is constant
within the pair of histories. Only the new coefficient on the extra
sign can separate them.

The assay does not cover collisions with another spare, loss of a
referenced unit, recombination through a reference, or selection
under the price of an extra unit. No gain in survival or reproduction
has been demonstrated.

## Reproduce

[Plan](CROSS_PLAN.md) · [Code](cross.mjs) · [Inputs](inputs.json)

Run `node examples/research/duet/experience/duplication/access/cross.mjs`.
The analysis ran in JavaScript on public data. The filesystem replay later passed under Node.js 24.24.0. The final four fields count existing and
new distinctions, with the original numbering in the plan. Tally
columns before storedChange give counts, not proportions.

| Inputs | Allocation | Summary | Per origin | Example |
| --- | --- | --- | --- | --- |
| 1,16,31 | Balanced | [Totals](cross_1_16_31_balanced_summary.csv) | [Rates](cross_1_16_31_balanced.csv) | [Case](cross_1_16_31_balanced.json) |
| 1,16,31 | Extreme | [Totals](cross_1_16_31_extreme_summary.csv) | [Rates](cross_1_16_31_extreme.csv) | [Case](cross_1_16_31_extreme.json) |
| 100,500,900 | Balanced | [Totals](cross_100_500_900_balanced_summary.csv) | [Rates](cross_100_500_900_balanced.csv) | [Case](cross_100_500_900_balanced.json) |
| 100,500,900 | Extreme | [Totals](cross_100_500_900_extreme_summary.csv) | [Rates](cross_100_500_900_extreme.csv) | [Case](cross_100_500_900_extreme.json) |
