# Easier eligibility helps in a crisis. Earlier history still matters.

All 96 pairs from the [fertility replication](../fertility/RESULTS.md)
recreated their original observations exactly. Each of the 192 populations
was at 512 agents at tick 57,600. We ran six continuations per population
with evolution still active, keeping all extinctions. The
[plan](FUTURES.md) was frozen at 91d7839. These are new interventions
on previously studied origins, not independent evidence for the
original difference.

## Full histories and shorter access to memory

The threshold is the minimum energy **per resting parent** after
metabolism. The price was always 15 per parent. Low risk is 144
per 1,024 and high risk 384 per 1,024. Counts are worlds with any
living agents at step 72,000. Each cell has denominator 96.

| During development | In the future | High risk, intact | High risk, two readings | Low risk, intact |
| ---: | ---: | ---: | ---: | ---: |
| 40 | 40 | 25 | 0 | 96 |
| 40 | 60 | 9 | 0 | 96 |
| 60 | 40 | 47 | 0 | 96 |
| 60 | 60 | 34 | 0 | 96 |

At high risk the fully paired comparisons are as follows. A plus or
minus counts a seed with a difference in the indicated direction or
against it. P values are two-sided exact sign tests, excluding ties,
multiplied by five.

| Oriented comparison | Plus | Minus | Tied | Difference in percentage points | Adjusted p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Developed at 60 vs 40, tested at 40 | 36 | 14 | 46 | +22.9 | 0.0130 |
| Future 40 vs 60, developed at 40 | 16 | 0 | 80 | +16.7 | 0.000153 |
| Future 40 vs 60, developed at 60 | 13 | 0 | 83 | +13.5 | 0.00122 |
| Always 60 vs always 40 | 25 | 16 | 55 | +9.4 | 1 |
| Development advantage at 60 vs at 40 | 16 | 13 | 67 | +3.1 | 1 |

No absolute interaction was two. All 43 populations that survived the
original high-risk future with threshold 60 also survived with 40.
Another 29 survived only with the easier rule across the two histories.
The 72 successes under the easier rule are correlated within the 96
origins. The loss of access to an easier rule at the original boundary
is insufficient to explain the earlier difference. Earlier development
still mattered when eligibility later stayed easy. No interaction was
established and the always-strict strategy did not demonstrably beat
the always-easy strategy. Do not rank the four histories by their
observed counts alone. Intact low-risk survival was saturated even when
the threshold changed. That ceiling has little discriminatory power.

The two-reading copy keeps the most recent two energy readings and
repeats the older one when replaying the agent's inherited circuit.
It has the same width, mutation rules and price. All 384 restricted
high-risk continuations died by 62,761. This is a joint intervention
on older inputs, not evidence that every older reading is needed or
that a particular alternative representation is impossible.

## Why did the earlier easy populations make so many babies?

Exploratory accounting on the same recorded histories. Across all
96 pairs, count decisions by living agents, including final decisions.
A larger living population offers more opportunities per world tick.

| Exposure | Births at 40 | Births at 60 | Difference | Pairs higher at 40 |
| --- | ---: | ---: | ---: | ---: |
| First 28,800 | 9,253,775 | 7,853,981 | +1,399,794 | 96 |
| Next 28,800 | 8,766,641 | 8,766,574 | +67 | 45 |
| Full 57,600 | 18,020,416 | 16,620,555 | +1,399,861 | 96 |

Write B for births, D for living decisions and r for B/D. For each
pair the birth difference equals the decision difference times the
two-rate mean plus the rate difference times the two-decision mean.
Using each full history, the first term sums to 1,198,096.38 (85.6%)
and the second to 201,764.62. Summing the decomposition at 2,400-tick
resolution raises the first share to 89.5%. In the second half alone
+41,258.50 from additional decisions almost exactly cancels −41,191.50
from the rate. This identity depends on time resolution. It does not
assign causal effects to mediators.

Mean net food per decision was lower in **all 96** easier histories
(0.643 vs 0.734). Parent–child births were more frequent in all 96,
but births between parents sharing at least one parent were less
frequent in all 96. The categories can overlap. In 87 of 96 pairs,
the easy histories had fewer births that produced another parent
within the same 2,400-tick window in the second half. That last
measure censors later reproduction. The [allocation study](PLAN.md)
counts parenthood across interval boundaries. The [timing study](TIMING.md)
tests whether the earlier period mattered more on fresh origins.

## Reproduce

From the repository root, choose a new output directory.

```bash
d=examples/research/duet/experience/gate
mkdir -p results/futures
python3 -BS "$d/futures.py" results/futures/panel.csv --jobs 6
python3 -BS "$d/reciprocal.py" results/futures/panel.csv results/futures/res
```

The previous panel digest is embedded in the generator. The analysis
writes one row per continuation to `origins.csv`, the five comparisons
to `effects.csv` and the per-origin accounting to `halves.csv`.
