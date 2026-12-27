# Easier mating increased turnover and reduced resilience

All counts are worlds from matched starts. The eligibility threshold is
the minimum energy **each** parent must have to mate. They still pay
15 each and the child receives 30. Only the first 57,600 ticks differ.
At the risk increase, the threshold is 60 for everyone until 72,000.
Storage is free. These runs begin with 256 prepared foragers, no memory
genes and room for up to six expressed units. All zeros count.

## First series and the impossible start

[Original plan](PLAN.md) at 348950f, [follow-up](BOUNDARY.md) at
5e00f2d, with the flag test at 148c1c0. The latter reuses the 32 seeds after discovering the problem
with 90. Response is the signed fraction of decisions that depend on a
gain in the older balance comparison, in percentage points. Late mild
probes pool three windows per seed. Empty denominators contribute zero.

| Threshold | Living at 57,600 | Living at 72,000 | Mean births before shock | Mean population over mild ticks | Response |
| --- | ---: | ---: | ---: | ---: | ---: |
| 40 | 32 | 6 | 187,880 | 510.17 | +7.27 |
| 60 | 32 | 13 | 172,825 | 474.84 | +21.91 |
| 90 | 0 | 0 | 0 | 1.25 | 0 |
| 65 | 31 | 14 | 156,310 | 431.68 | +23.29 |
| 66 | 16 | 5 | 71,931 | 198.32 | +8.35 |

The prepared policy rests from 64 and can gain at most three in one
step. The maximum founder balance is 66. At 90 there is no first child
and hence no mutation. In contrast, 40 and 60 allow exactly the same
founding pairs. Their difference can appear after policies change.
The native scoring and tie checks are in [world.cpp](world.cpp).

Mating at 40 produced more births in 32 of 32 matched pairs. Survival at
60 won 10 pairs and lost 3 with 19 ties, adjusted p = 1. Neither follow-up
threshold beat 60 on all three endpoints either. Every challenge copy
limited to two readings died. The signed response flag of at least 0.25
transferred to the follow-up thresholds. At 65, 11/12 flagged and 3/20
others survived. At 66, 5/5 flagged and 0/27 others survived. Adjusted
two-sided Fisher probabilities were 0.0000588 and 0.00000993. Half of
the 66 starts died before the test. Among the living the split was
5/5 against 0/11. The two thresholds share keys.

## Independent replication

[Plan](REPLICATION.md) at 6c5d4d6, 96 new paired worlds, three tests.
The survival result in the first series had failed. No first-series
pair contributes to these results.

| Before and after the common shock | 40 | 60 |
| --- | ---: | ---: |
| Births before shock | 18,020,416 | 16,620,555 |
| Deaths before shock | 17,995,840 | 16,595,979 |
| Mean population across mild ticks | 509.93 | 475.90 |
| Population at the switch in every history | 512 | 512 |
| Mean late response | +4.69 pp | +19.52 pp |
| Surviving populations | 9/96 | 34/96 |
| Surviving copies with two readings | 0/96 | 0/96 |

The 1,399,861 extra births exactly match the additional deaths. That
identity follows from equal initial and final populations. It is not
independent evidence for a mechanism. Easier mating kept the population
near capacity for more of the run. The later survival difference was
26.04 percentage points in favor of 60.

| Predicted advantage | Wins | Losses | Ties | Adjusted p |
| --- | ---: | ---: | ---: | ---: |
| More births at 40 | 96 | 0 | 0 | 7.57 × 10⁻²⁹ |
| Stronger response at 60 | 61 | 34 | 1 | 0.02194 |
| More survival at 60 | 32 | 7 | 57 | 0.000211 |

All three passed the planned two-sided sign tests with correction for
three comparisons. A reproduction rule changed the outcome. It also
changed reserves, partner availability, vacancies and mutation supply.
The experiment does not identify which change mediated the effect.

## Why counting descendants can mislead

For one eventual survivor paired with one eventual failure within the
same arm, the probability of a higher late birth count in the survivor
was 0.272 at 40 and 0.227 at 60, counting ties by halves. Counting
children that became parents within the same window made the rankings
0.112 and 0.076. For the first three windows they were 0.572 and 0.520.
Late food and response ranked much better (0.964/0.944 and 0.986/0.954).
These are retrospective rankings, not out-of-sample forecast scores.

At 40 the flag identified four survivors in four flagged worlds but missed 5 of the 9
survivors (5/92 unflagged). At 60 the split was 26/30 against 8/66.
Only the follow-up at 65 and 66 specified a formal test of this flag.

The archive has separate fertility and fertility_fresh directories.
See each res/origins.csv, effects.csv and rank.csv, plus the first
series' forecast.csv. [Analysis](analyze.py) keeps the families apart.
For the combined test see [joint](../joint/RESULTS.md).
