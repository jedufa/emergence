# Follow-up decision rule for selecting donor genotypes

The crossed-host test identified strict separation as a predictor. Before running additional recipients, freeze this test of a selection intervention. It asks whether changing which diploid network genotypes found a recipient changes survival. It cannot isolate the effect of one coefficient, eliminate linked traits, or establish that a specific score criterion is logically necessary.

## Origins and assignment

All 128 original late origins receive a new ordinary-cleanup recipient. Always evaluate the usual unselected census draw, including blank networks for the three absent sources. Use zero-based origin i. The host seed is 816000019 + 2089i. The founder draw key is 817000021 + 2141i. A separate NumPy default_rng with seed 818000023 + 2203i selects pools. The source chromosomes, sign convention, recipient background, mutation settings, 1,800-tick horizon and probes follow the crossed-panel protocol. No selection uses recipient outcomes.

The conditional experimental population is the 122 origins containing both correctly separating and other networks at tick 5,400. Deduplicate unordered chromosome pairs by taking the first occurrence in living-slot order. Keep the representative's original copy order. Within each origin let m be the smaller of the two genotype counts. Select m distinct genotypes uniformly without replacement from each of three lists in this order.

1. Correctly separating, with the original sign convention.
2. All others, including incorrect separation.
3. All distinct pairs regardless of separation.

For each list use its own random permutation, truncated to m entries. For these three arms sample with replacement using the **same** founder draw indices. Therefore each arm has the same number of available and actually assigned distinct diploid genotypes, with the same vector of multiplicities. This does not equate distances between genotypes, haplotype diversity or native mutation histories. The usual census draw retains its frequency weighting and is descriptive. Keep all unselected recipients in the record and explicitly mark conditional arms unavailable for origins lacking either genotype class.

## Outcomes and uncertainty

On the eligible 122 matched origins, compare founder pools on (1) survival with correctly separating founders minus other founders, (2) distinct breeding children in the same comparison, and (3) survival with correctly separating founders minus the equal-size all-genotypes pool. Use 20,000 paired percentile bootstrap draws of whole eligible origins with NumPy default_rng(81917) and two-sided Bonferroni-adjusted 95% family bounds. Retain all losses and ties. Summarize exact composition after transfer descriptively. New network mutation is off. Ordinary mutation, selection and segregation continue, so correct separation may disappear or arise after transfer.
