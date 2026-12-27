# A useful warning about the population before risk rose

The [fresh test](DURATION.md) at 52c4777 identified a pre-shock behavior
that predicted which worlds would survive. It did **not** establish a
typical increase in survival time from retaining the extra history.
All 40 new origins reached the shock with 512 living agents. They began
with no added memory loci, a prepared gathering policy and the absolute
tick parity input masked.

## What predicted survival?

At the end of mild exposure, we asked how often gathering followed a
gain two ticks earlier but would have stopped after a corresponding
loss, minus the opposite fraction. The [matched probe](PLAN.md) holds
the two more recent balances fixed. Pool the last three mild windows
within each origin. All 40 had eligible probes. The signed response
averaged 9.69% across origins. A threshold of 25% was selected on the
earlier 32 worlds and fixed before running these 40.

| Mild response | Survived through 72,000 | Extinct | Total |
| --- | ---: | ---: | ---: |
| At least 25% | 4 | 2 | 6 |
| Below 25% | 0 | 34 | 34 |

The association passed the two-sided Fisher exact test with adjustment
across eight tests (p = 0.00131). Both false positives died. One lasted
1,597 and the other 4,404 ticks into the challenge. Four successes cannot
establish reliable sensitivity or justify discarding low-scoring worlds.
This test predicts the same model and risk schedule on new seeds. It
provides no calibration for different ecologies.

| Mild measurement | Spearman correlation with intact challenge duration |
| --- | ---: |
| Signed response | +0.550 |
| Share at depth three or above | +0.546 |
| Mean expressed width | +0.499 |
| Net food per decision | +0.491 |
| Births | −0.313 |
| Children who became parents in the same window | −0.416 |
| Census | Constant |

Only the signed response had a planned correlation test. Its two-sided
permutation p after adjustment was 0.0016. Births and breeders per decision
had the same respective rank correlations as the counts. Width, depth,
energy and reproduction comparisons are descriptive. Depth was almost as
predictive by this measure. Differences between predictors were not tested.

## What did retaining history buy?

| Scoring during the hard challenge | Mean ticks | Median ticks | Survived / 40 |
| --- | ---: | ---: | ---: |
| Intact | 2,370.55 | 840.5 | 4 |
| Two balances repeated | 838.63 | 822.0 | 0 |
| Two balances from zero | 801.18 | 795.0 | 0 |
| Third replaced by second | 841.65 | 790.5 | 0 |
| Fourth replaced by third | 2,367.03 | 863.0 | 4 |

Duration is capped at 14,400 ticks. The four intact survivors were also
the four fourth-replacement survivors. Those four contributed 54,358 of
61,156 net ticks gained against third replacement (88.9% rounded).
This is a post hoc accounting of observed outcomes conditioned on
survival. It cannot characterize all future survivors or establish
a population-wide effect.
The mean paired gain was 1,528.9 ticks, the **paired median was zero**.
The median of differences can differ from the difference of medians.

| Paired duration advantage | Longer / shorter / tied | Median difference | Adjusted p |
| --- | ---: | ---: | ---: |
| Intact vs repeated | 20 / 11 / 9 | +2 | 1 |
| Intact vs zero | 22 / 12 / 6 | +44 | 0.972 |
| Intact vs third | 18 / 12 / 10 | 0 | 1 |
| Fourth vs third | 19 / 12 / 9 | 0 | 1 |

Only ten of 40 gains over third replacement exceeded the 240-tick
margin, 30 fell short and none tied. This result passed in the
**opposite direction** to the proposed practical improvement
(adjusted p = 0.0178). Ten pairs favored intact by at least 240 ticks
and three favored third replacement by at least that much.
The binary survival comparison against third replacement also missed
(adjusted p = 1). The exploratory direction from the earlier 32 origins
therefore failed to confirm as a consistent gain across the new origins.

## All flagged worlds

| Index | Seed | Mild response | Intact duration | Third replaced | Final intact census |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 3940050064 | 54.09% | 14,400 | 689 | 504 |
| 13 | 3940130136 | 76.18% | 14,400 | 1,077 | 442 |
| 18 | 3940180181 | 66.45% | 14,400 | 765 | 492 |
| 27 | 3940270262 | 28.05% | 1,597 | 832 | 0 |
| 32 | 3940320307 | 59.72% | 4,404 | 670 | 0 |
| 34 | 3940340325 | 49.14% | 14,400 | 711 | 356 |

See [duration.py](duration.py) and the [reproduction commands](README.md#reproduction).
An unbranched run of any flagged or unflagged world accepts the zero-based
index via `--one`. The table retains both flagged failures.
