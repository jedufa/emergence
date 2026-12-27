# Sharing early costs helped even after every owner had to pay

An agent of width w incurs a single debit with probability w/128 per tick.
Under personal payment the owner pays. Under shared payment a living
agent is chosen for each debit, without replacement. The same state incurs the same total
bill. As populations diverge, exposure, total spending and individual
survival can all change.

## Exploratory switches

[Plan](PLAN.md) at cac1716, on the same 48 origins as [upkeep](../upkeep/RESULTS.md).
The first four sets were known at design time. The 24 mild windows in
each replay matched. At 57,600, all switched histories continued from
their current state under the harder risk and the stated payment rule.

| Early rule | Later rule | Survived to 72,000 | Survived to 115,200 |
| --- | --- | ---: | ---: |
| Personal | Personal | 5 | 5 |
| Shared | Personal | 19 | 19 |
| Free | Personal | 12 | 12 |
| Shared | Shared | 19 | Outside plan |
| Personal | Shared | 4 | Outside plan |

With personal futures the shared start won 17, lost 3 and tied 28,
adjusted p = 0.0206 at each endpoint. Without the four seen sets it
was 15/44 versus 4/44, adjusted p = 0.102. This sensitivity made a
fresh test important. The free start did not beat the personal start
after correction. With shared futures the shared start won 17, lost
2 and tied 29 at 72,000, adjusted p = 0.00583. No switched copy with
two available readings survived. The two endpoints share a history.

## Replication on 64 new pairs

[Plan](../carry_fresh/PLAN.md) at 26766cd. Threshold 60, prepared
foragers, no added units initially. At the risk increase both groups
continued under personal payment. Each row uses two-sided paired sign
tests with ties omitted and a factor of six, one observation per seed.

| Comparison | Shared early | Personal early | Wins / losses / ties | Adjusted p |
| --- | ---: | ---: | ---: | ---: |
| Survive to 72,000 | 17 | 1 | 16 / 0 / 48 | 0.000183 |
| Survive to 115,200 | 17 | 1 | 16 / 0 / 48 | 0.000183 |
| Mean width at 57,600 | 3.473 | 1.526 | 58 / 6 / 0 | 5.42 × 10⁻¹¹ |
| Late signed response | +16.42 pp | +0.93 pp | 42 / 20 / 2 | 0.0429 |

The fifth and sixth tests each compared the 17 shared-history survivors
with a copy at the shock. Keeping only two readings or replacing the
third reading alone with the second gave zero survivors. Both tests
won 17, lost 0 and tied 47, adjusted p = 0.0000916 each. Both personal
restrictions also gave zero. All six planned comparisons passed.

The 0.25 flag separated 16/17 from 1/47 in the shared group and 1/1 from
0/63 in the personal group. These are descriptions. A history advantage
can involve extraction of useful information, the cost of accumulating
blank units, energy reserves, family structure and many other changes.
There is no isolated effect of one such mediator here.

Read carry/res and carry_fresh/res in the archive. The two analyzers
are [here](analyze.py) and [here](../carry_fresh/analyze.py). A separate
[four-way experiment](../joint/RESULTS.md) crosses payment and eligibility.
