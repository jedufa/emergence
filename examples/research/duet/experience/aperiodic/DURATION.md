# Did the extra history buy time even when many populations died?

This is a new test motivated by the [first panel](PLAN.md). Its seven
comparisons did not pass. In an exploratory reanalysis of those same
32 seeds, masked worlds lasted longer than third-balance substitution in
25 cases, shorter in five, tied in two. The mean paired gain was 1,571
ticks and the median was 84. Three intact survivors had mild response
scores between 44% and 66%. These observations motivate the new endpoints
and threshold. None of those origins enters this confirmation.

Run 40 fresh seeds `3940000019 + 10009 * i` for i from 0 to 39. Use
the exact same masked arm, thresholds, recurrence, zero added loci at
founding, prepared policy, six-unit ceiling, mutation and challenge
copies as before. No garden or transition to a fresh calendar at the
shock. Keep every failure, all observations and all ties. Permit only
technical reruns at unchanged settings.

## Endpoints and tests

For each challenge sum the actual number of ticks between the risk
increase and extinction, capped at 14,400. A source already lost scores
zero. Report each mean and the paired mean and median differences.
For practical scale also count pairs winning or losing at least 240 ticks
(1/60 of the challenge). An effect of this size is specified as a duration
margin, not a threshold for biological importance.

Test eight hypotheses together. For the first six use exact two-sided
paired sign tests over whole origins, dropping ties. For tests 1–5,
D stands for the capped duration. The comparison names refer to the
[scoring controls](PLAN.md).

1. D intact − D short, repeating the earlier of the two latest balances.
2. D intact − D zero, starting reconstruction anew with two balances.
3. D intact − D third, replacing only balance three with balance two.
4. D fourth − D third, targeting adjacent ages.
5. D intact − D third − 240, testing a stricter margin.
6. Intact survival minus third survival at 72,000.
7. Association of a pre-shock flag with intact survival at 72,000.
8. Spearman correlation of the pre-shock signed response with D intact.

For 7 flag a source when its signed response is at least 0.25. For the
signed response pool the last three 2,400-tick mild observation windows
per origin exactly as in the original protocol. Use zero if the eligible
denominator is missing. Compare flagged and unflagged survival with
two-sided Fisher exact p, summing tables with conditional probability at
most the observed probability. Use p = 1 for an empty group. For 8 use
midranks and 19,999 independent shuffles of the response ranks using
Python random.Random(2701217). Count absolute rank correlations at least
as large as observed. Add one to numerator and denominator. A constant
variable gives p = 1.

Apply Bonferroni across eight tests and require positive direction and
adjusted p below 0.05. Require 1–3 together for consistent evidence of
longer duration. Require 4 separately for timing specificity, 5 for a
typical gain above the 240-tick margin, and 6 for increased endpoint
survival. A favorable duration sign test alone does not establish a
positive population mean. Tests 7 and 8 concern prediction in these
new origins. The threshold is chosen after seeing the first panel.
A good predictor is not by itself a causal mechanism.

## Descriptive comparison

Rank raw births, successful breeders (born and subsequently a parent
in the same measurement window), net food per decision and both
reproductive counts per decision over the same three mild windows.
Also rank the final mild census, mean expressed width and fraction at
depth three or above. Report each Spearman correlation with intact
duration. Empty ratios contribute zero. A constant predictor has no
defined correlation. These comparisons have no separate decision rule
and cannot establish that one predictor outperforms another.
