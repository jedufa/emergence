# The cost of reaching a useful structure

The [connected-only test](PLAN.md) repeats the 48 prepared founder
seeds. The circuit still grows by adding blank rows. A unit was billed
only when part of a path from energy to different output coefficients.
A connected unit can be redundant or silent on actual decisions.

| Price | Paid units | Ever reached depth three | Still had a deep agent | Mean actual width | Mean charged width | Alive at 72,000 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1/128 | All | 48 | 24 | 1.89 | 1.89 | 5 |
| 1/128 | Connected | 48 | 37 | 2.49 | 1.26 | 8 |
| 1/32 | All | 28 | 1 | 0.70 | 0.70 | 1 |
| 1/32 | Connected | 47 | 20 | 1.66 | 0.30 | 1 |

Means use all 48 origins at 57,600, zero for an absent population.
All 48 sources were alive at 1/128 and 47 in each arm at 1/32.
In total the new rule collected 6,771,741 and 9,520,850 energy during
the two mild panels. This also reduces the total cost. No claim follows
about different liability with a fixed budget.

At 1/32 the new rule changed the chance of producing a deep birth
(20 wins, one loss, 27 ties). It also increased the fraction at depth
three at the shock (same win counts, mean +1.73 percentage points).
Both adjusted p = 0.000252. More populations held at least one such
controller, yet those controllers remained rare. There was one survival
unique to each arm. At 1/128 the mean fraction at depth rose by 7.00
points but uncertainty remained (30/15/3, adjusted p = 0.428). Survival
gave 5/2/41 discordances and ties, adjusted p = 1.

All three restricted copies failed for every source. Against eight
intact wins at 1/128, adjusted p = 0.09375 per restriction. The one
intact win at 1/32 gave adjusted p = 1. This series supports a structural
effect under high costs. It did not establish a survival advantage.

```bash
e=examples/research/duet/experience
python3 -B "$e/dormant/study.py" paths.csv --jobs 4
python3 -B "$e/dormant/study.py" paths.csv --analyze upkeep.csv paths-out
```
