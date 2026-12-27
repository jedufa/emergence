# How often did the result recur?

A useful measurement made before the risk increase predicted which
populations survived. Simply finding one copy of the first circuit
did poorly. Even the better measurement made two persistent errors.

## Who is counted

These are three disjoint sets of founder keys under one law, S2400.
All 256 agents in each world begin with independent random action
matrices, no added memory, and 30 energy. During the first 2,400 steps
gatherers as well as resting agents can become parents. Subsequently
only resting agents can. Through step 57,600 the cost of extra units
is redistributed within the population. Charges then fall on each
agent individually. A risk increase at that same boundary tests
survival through 72,000. The switch is not an adaptive decision.
There is no selection of a preferred checkpoint.

| Stage | Starts | Alive at 57,600 | Intact at 72,000 | Two readings | Third replaced |
| --- | ---: | ---: | ---: | ---: | ---: |
| [First comparison](../opening/LONG_RESULTS.md) | 256 | 46 | 4 | 0 | 0 |
| [First repeat](VALIDATION.md) | 256 | 64 | 7 | 0 | 0 |
| [Prospective forecast](FORECAST.md) | 512 | 126 | 7 | 0 | 0 |
| Descriptive sum | 1,024 | 236 | 18 | 0 | 0 |

All 788 early failures stay in the denominator of the last row.
The endpoint requires at least one living agent. A pair with no
entrants contributes a tie. The two-reading restriction repeats B for
earlier history. The third-only restriction substitutes B for C while
leaving other ages available. A is the latest balance, B the one
before, C the next older. Both changes apply to scoring after 57,600.

Both repeat panels had seven intact-only survivors and no reverse
pairs for each restriction, with 249 and 505 ties respectively. Each
two-sided exact sign test gave 0.015625, or **0.0625 after multiplying
by four**, short of the predeclared criterion. The first comparison
had unadjusted p = 0.125. The descriptive sum is useful for showing
frequency. The three panels did not constitute a single planned test.
Only the first compared different openings and payment rules.

## What we learned before the last 512

The first four successes motivated the [transmission analysis](RESULTS.md)
and [other circuit checks](USE.md). The [first repeat](VALIDATION.md)
was fixed in 5c5cdb6. In its 64 entrants the original address-specific
presence test caught three of seven with four false positives. Searching
all isolated triples caught the same number with six false positives.
Adjusted one-sided Fisher probabilities were 0.09583 and 0.20699.
Neither passed. The pre-existing response flag descriptively caught
six with no false positives.

Looking at [other ways to combine three readings](../filters/RESULTS.md)
suggested counting how many agents had any of three oriented output
expressions, C−B, A−2B+C or C−A. They are defined by the sign of the
rest versus gather weight and the coefficients before saturation.
Each individual counts at most once. There is no test here of
communication or intentional information sharing.

## Forecast before the challenge

Commit 5ba27fd fixed the next 512 seeds, the one-third carrier cutoff,
the 25% signed response cutoff, and the statistical analysis. Scores use
only information available through step 57,600. We rechecked the carrier
census independently from stored states. Neither score is an input to
the world. The following tables use only the 126 entrants, since earlier
failures cannot be scored. The other 386 still count as failures in
the overall rate.

| Positive flag | Hit | Miss | False alarm | Correct rejection | Adjusted p |
| --- | ---: | ---: | ---: | ---: | ---: |
| At least one third carry a pattern | 6 | 1 | 1 | 118 | 3.951 × 10⁻⁸ |
| Signed response at least 25% | 5 | 2 | 0 | 119 | 3.439 × 10⁻⁷ |

Both associations pass the four-test adjustment. Each continuous score
correctly ordered 832 of 833 success/failure comparisons with no ties.
Those comparisons reuse the same seven survivors and 119 failures.
They are **not 833 trials**, and the two scores are not independent.
Neither score is established as superior.

The response flag missed 4081451447 (8.81%) and 4086305674 (17.47%).
The carrier flag missed 4081451447 (138/512) and flagged a failure,
4082144908 (200/512). In the [subsequent eight fields](../filters/FIELD_RESULTS.md)
the miss survived all eight and the false alarm none. No monotone
increase in the carrier cutoff can sort this pair correctly. The
[follow-up protocol](../filters/EXCHANGE.md) changes the interval used
by particular outputs to investigate that failure. It is exploratory.

## Where to check the arithmetic

In the archive, see `opening/fresh`, `origin_link/validation/res`,
`origin_link/forecast/res` and `filters/fields/res`. The latter three
include one record per origin or population. The tests, flags, continuous
rank comparisons, snapshots, and original simulation windows are
retained. [Commands](README.md) include regenerating the observations.
The parent [series overview](../OPPORTUNITY.md) gives the full audit.
