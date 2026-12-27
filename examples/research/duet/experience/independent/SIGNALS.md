# Births ranked the best transfers close to last

We asked a retrospective question. Pick one source whose later hard
test succeeded and another whose test failed. How often did the winner
have **more** of a measured quantity before that test? Give ties half
credit. This is the area under the ROC curve for a single score. A value
of 0.5 is chance ranking. A value near zero means the higher score usually
belongs to the failure.

The two sets of 96 sources used the same conditions through the last
source census. The [first](RESULTS.md) sent genomes to fresh hosts for
7,200 ticks. The [second](../memory/UNBROKEN.md) changed the environment
in place and observed 14,400 further ticks. Every source was still alive
at 57,600. Every label refers to that source's intact harder test at
57,600, even in the early rows. Births and new breeders concern the
preceding 2,400 ticks. Population and carrier share are endpoint measurements.

## Diagnostic, chosen after seeing outcomes

For the three count columns, keep a world when more than half of living
individuals encode an opposing comparison. A hit is a success kept,
a false positive is a failure kept, and a miss is a success discarded.
For the four ranking columns use the original quantity, without a cutoff.

| Panel | Tick | Hits | False positives | Misses | Carrier share | Population | Births | New breeders |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| transfer | 14,400 | 11 | 0 | 67 | 0.667 | 0.650 | 0.524 | 0.531 |
| transfer | 28,800 | 51 | 0 | 27 | 0.947 | 0.614 | 0.233 | 0.130 |
| transfer | 43,200 | 67 | 0 | 11 | 0.989 | 0.556 | 0.160 | 0.044 |
| transfer | 57,600 | 76 | 0 | 2 | 0.997 | 0.500 | 0.079 | 0.025 |
| continuous | 14,400 | 8 | 0 | 64 | 0.657 | 0.456 | 0.471 | 0.468 |
| continuous | 28,800 | 42 | 2 | 30 | 0.846 | 0.452 | 0.363 | 0.278 |
| continuous | 43,200 | 62 | 5 | 10 | 0.913 | 0.521 | 0.231 | 0.144 |
| continuous | 57,600 | 71 | 8 | 1 | 0.904 | 0.500 | 0.174 | 0.117 |

At the final checkpoint the world with more children reaching parenthood
was the successful one in just **2.5%** of transfer pairings and **11.7%**
of in-place pairings, including half credit for ties. In both sets a rule
keeping only populations with a majority of comparison carriers at tick
14,400 would have discarded over 85% of eventual successes. Requiring
successful early challenge would have discarded 70 of 78 later transfers
and all 72 later in-place successes.

This finding is consistent with the [matched intervention](../memory/UNBROKEN.md)
where blocking temporal comparison increased reproduction in the mild
environment but destroyed persistence under stress. It does not show
that reducing births causes resilience. The carrier definition uses known
architecture. It is an informative diagnostic here, unsuitable as a general
evolutionary reward. The paired rankings share observations. Do not treat
pairs as independent replications or use these retrospectively selected
numbers as validated performance on future worlds.

Run [signals.py](signals.py) with the independent fresh.csv and unbroken.csv
as its two arguments. It produces all 48 rows, including the intervening
censuses. Carrier comparisons use exact rational numbers.
