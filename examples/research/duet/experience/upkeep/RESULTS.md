# Who pays for memory changes which populations can keep it

The [48-origin plan](PLAN.md) began at df673fb. Each origin starts
five times with the same prepared foragers, 256 agents at energy 30,
no added loci, blank structural additions and a ceiling of six.
A price of 1/128 means a four-unit individual generates a one-energy
bill with probability 4/128 each decision. In a shared world that bill
is part of a lottery across living individuals, including individuals
with no extra units. No agent can view or act on the cost schedule.

## Personal costs selected smaller circuits

| Fee rule | Alive before shock | Origins ever reaching depth three | Still at that depth¹ | Mean width¹ | Survived shock | Two readings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Free | 48 | 48 | 44 | 3.32 | 16 | 0 |
| Personal 1/128 | 48 | 48 | 24 | 1.89 | 5 | 0 |
| Shared 1/128 | 48 | 48 | 47 | 3.78 | 19 | 0 |
| Personal 1/32 | 47 | 28 | 1 | 0.72 | 1 | 0 |
| Shared 1/32 | 45 | 48 | 44 | 3.97 | 3 | 0 |

¹ At tick 57,600, count any living agent with depth ≥3. Width is the
mean expressed size per living population, equally weighting living
origins. All survival figures out of 48. A path from a balance input
through three units to an output contrast need not change a decision.

At 1/128, all 48 owner-paid populations produced a deep path. Half
had lost every such controller by the shock. At 1/32, just one of 28
histories which produced such a path retained one. These endpoints
cannot distinguish drift, deletion, replacement by a different family
or selection on linked traits in any one case.

Across the 48 pairs at the lower price, shared minus owner width was
positive in 40 and negative in eight, mean +1.892 units, adjusted
p = 0.0000529. At the higher price every one of the 44 jointly living
pairs was positive, mean +3.212, adjusted p = 1.82 × 10⁻¹².
At the lower price 17 pairs survived only when shared, three only when
personal, 28 tied, adjusted p = 0.0412. At the higher price that
contrast failed (3/1/44, adjusted p = 1), but free vs owner passed
(15/0/33, adjusted p = 0.000977). Free vs owner at the lower price
did not pass (15/4/29, adjusted p = 0.307). The 16 tests share one
Bonferroni factor.

## What was actually charged?

| Rule | Unit-ticks | Debits | Mean width of payers² | Paid at zero width |
| --- | ---: | ---: | ---: | ---: |
| Personal 1/128 | 1,701,913,961 | 13,299,470 | 2.67 | 0 |
| Shared 1/128 | 3,272,518,294 | 25,569,404 | 3.48 | 2,422,036 |
| Personal 1/32 | 812,055,724 | 25,385,421 | 1.63 | 0 |
| Shared 1/32 | 2,998,359,197 | 93,696,372 | 3.64 | 8,332,068 |

² Weighted by debit, pooled over mild decisions. Every tick reconciled.
Shared worlds paid *more* in aggregate because width and demography
changed. The lottery preserves the number of bills on each current
state. It cannot hold the budget fixed between evolving populations.
Around half of births involved a parent-child or shared-parent pairing
in every arm. Partner availability and the fixed 512 slots matter.

## What did a longer history buy?

In the last 7,200 mild ticks the private two-reading alternative changed
95,774 rest/gather decisions among 9,301,517 sampled owner-paid decisions
at 1/128. In 80,049 cases the actual choice had the larger immediate food
return, in 9,861 it had the smaller. Other switches contribute zero.
The calculation omits the future value of mating or conserving the site.
The mean gain across all 48 origins was 0.0312 energy per sampled decision.
The sign test gave 17 positive, seven negative, 24 tied, adjusted p = 1.
Signed responsiveness gave 20/5/23, adjusted p = 0.0652.

At 1/32 there were 4,939 rest/gather switches in 9,070,572 decisions.
Virtually all leverage came from the [selected survivor](../thrift/README.md).
Both payment rates produced zero survivors under *any* of the three
scoring restrictions. Five intact wins at 1/128 or one at 1/32 were too
few to pass. **Neither personal price passed the joint usefulness rule.**
Failure of the population criterion coexists with a reproducible individual
mechanism.

## What would we have predicted from reproduction?

Each entry is the chance that a randomly paired survivor outranked
a failure, conditional on both being alive before the shock. Ties count
one half. Columns use the observations taken before the risk changed.
The pairs are correlated. No extra sample size comes from counting them.

| Condition | Births | Children becoming parents | Net food | Fewer spoils | Response | Food value | Depth fraction | Width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Free | .279 | .146 | .941 | .969 | 1.000 | 1.000 | .973 | .955 |
| Personal 1/128 | .293 | .093 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Shared 1/128 | .147 | .025 | .985 | .993 | .991 | .993 | .972 | .933 |
| Personal 1/32 | .043 | .043 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Shared 1/32 | .206 | .278 | .849 | .921 | .929 | .913 | .770 | .833 |

Breeding children are newborns that had children themselves within
that same census window. More relevant births can just mean more slots
vacated. The .043 row has a single survivor. Predicting a later stress
test is different from winning a competition to reproduce now. See the
[direct manipulation](../fertility/PLAN.md), [switch](../carry/PLAN.md)
and [new replication](../carry_fresh/PLAN.md).

Full recording totals including copies are 8,448 windows, 14,791,489
executed world ticks, 6,677,793,795 decisions and 42,151,038 births.
Reproduce from the repository root with Python 3.10+ and C++20 g++.

```bash
e=examples/research/duet/experience
python3 -B "$e/upkeep/run.py" upkeep.csv --jobs 6
python3 -B "$e/upkeep/analyze.py" upkeep.csv costs
```
