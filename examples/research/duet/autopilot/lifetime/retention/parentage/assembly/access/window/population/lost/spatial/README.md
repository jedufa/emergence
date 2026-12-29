# Ranking missing pairs in 15 populations that went extinct

29 December 2026 · [Plan](../../local/OFFSETS.md) · [Evidence](results.json) ·
[Return census](../README.md) · [Original ranking](../../local/RANKING.md)

The nearby count ranked a returning combination above a missing one
in **71.70%** of comparisons with half credit for ties. Counting all
carriers scored **56.29%**. The increase of **15.42 percentage points**
met the prediction of a positive pooled difference. All 15 populations
supplied comparisons. Eleven scored higher with the nearby count and
four scored lower.

| Starts | Informative windows | Comparisons | All carriers | Nearby | Gain (pp) |
|---|---:|---:|---:|---:|---:|
| Original phase | 20 of 102 | 513 | 55.85% | 69.01% | +13.16 |
| Other phases | 2,447 of 11,457 | 59,294 | 56.29% | 71.73% | +15.44 |
| All | 2,467 of 11,559 | 59,807 | 56.29% | 71.70% | +15.42 |

| Starts | Nearby hits / cases | Distant hits / cases | Distinct returns hit | Hit from afar | Largest hit distance |
|---|---:|---:|---:|---:|---:|
| Original phase | 30 / 534 | 0 / 224 | 30 | 0 | 2 |
| Other phases | 3,453 / 65,516 | 0 / 25,135 | 88 | 0 | 2 |
| All | 3,483 / 66,050 | 0 / 25,359 | 88 | 0 | 2 |

The 3,483 successful forecasts cover **88 distinct returns**. Of the
100 returns in the earlier census of pairs absent at entry, 12 had
two identical strands and were excluded by design. All 88 remaining
events had a qualifying window. At the start of every successful
forecast the closest carriers were at most two steps apart. Most
nearby cases still failed to return within the window.

## Support by population

The rows follow the original assignment order among the 15 losses.
The [evidence](results.json) also gives the original and shifted
schedules separately. On the original phase two populations lacked
comparisons, nine ranked better by proximity and four ranked worse.

| History | Informative / all starts | Nearby hits / cases | Distant cases | Distinct returns hit | Comparisons | Gain (pp) |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 184 / 569 | 238 / 6,255 | 3,493 | 9 | 5,795 | +5.33 |
| 2 | 240 / 786 | 382 / 5,298 | 1,429 | 9 | 6,135 | +19.04 |
| 3 | 121 / 947 | 145 / 6,417 | 2,317 | 6 | 2,920 | +1.80 |
| 4 | 193 / 1,097 | 215 / 3,970 | 1,450 | 6 | 3,162 | +1.91 |
| 5 | 12 / 779 | 29 / 3,332 | 487 | 3 | 105 | −35.71 |
| 6 | 20 / 561 | 20 / 3,127 | 824 | 1 | 248 | +18.35 |
| 7 | 162 / 823 | 368 / 4,215 | 446 | 10 | 2,914 | +2.61 |
| 8 | 246 / 628 | 322 / 4,430 | 1,542 | 6 | 5,384 | +3.71 |
| 9 | 231 / 813 | 244 / 3,675 | 1,168 | 6 | 2,322 | +38.22 |
| 10 | 412 / 937 | 745 / 10,294 | 3,455 | 11 | 22,612 | +28.19 |
| 11 | 133 / 816 | 133 / 1,629 | 938 | 2 | 1,002 | +22.16 |
| 12 | 217 / 678 | 285 / 2,660 | 2,277 | 7 | 3,341 | −9.31 |
| 13 | 190 / 821 | 251 / 3,833 | 2,201 | 7 | 2,430 | +16.34 |
| 14 | 76 / 671 | 76 / 3,649 | 1,752 | 4 | 1,017 | −18.78 |
| 15 | 30 / 633 | 30 / 3,266 | 1,580 | 1 | 420 | −7.62 |

One population supplied 37.8% of the comparisons. In a supplementary
check outside the plan, omitting each population in turn left pooled
gains between 7.65 and 16.88 points. To reproduce this check subtract
each history's `gain_twice` and `comparisons` from the pooled totals,
then divide the first remainder by twice the second.

## What counted?

Use the [original rule](../../local/FORECAST.md) in every historical
challenge entrant that went extinct. Exclude the earlier loss before
entry and report the full survivor separately. Each window starts at
a mating census, after movement and deaths, before births. A candidate
is a combination of two distinct strands that was absent at entry,
appeared on an earlier completed boundary, and was missing at the
most recent boundary. Both strands must still have carriers. Include
candidates even if they never return.

Count all pairs of carriers who could supply the combination. For the
nearby score, count only those within four steps on the periodic grid.
Distance is the shortest path along grid edges. A hit means a birth
of the exact combination on the starting tick or any of the next 119
ticks. Compare each hit with each miss **at that start in that
population**. Award one point to a score ranking the hit higher, half
for a tie. Pool the points and divide by the number of comparisons.
The predicted increase was any strictly positive difference over
abundance when using all starts.

Only complete windows through extinction count. The original schedule
starts at 57,601 and repeats every 120 ticks. The shifted group contains
the other 119 starting phases. A return event counts once per population,
combination and gap-closing tick, even if several births or forecasts
identify it. The same return can be hit from both nearby and distant
starts. The overlapping windows measure timing sensitivity. They reuse
histories and outcomes, so they cannot increase the number of independent
populations or establish an effect of changing locations.

## Verification

The two historical builds produced byte-identical mating censuses
and agreed with the archived frames, donation records and birth clocks.
The census covers all 13,344 ticks through extinction, with 1,636,051
individual observations. An independent settlement calculation checked
partner choices and all 5,092 births, including parents, child identities
and slots. Separate lifetime and boundary counts verified presence and
absence. At each start the eligible set was checked against these
intervals. A search of birth times verified the first return.

Run from the checkout root. Tests use synthetic records and public
aggregates. Reuse the private directory from the [return census](../README.md)
as `work` if available, skipping its creation and replay. The remaining
commands observe the same archived trajectories in a fresh private
directory outside the checkout. No new worlds or altered trajectories
enter the comparison.

```sh
p=examples.research.duet.autopilot.lifetime.retention.parentage.assembly.access.window.population.lost
python3 -BS -m unittest "$p.spatial.test_spatial"
work=$(mktemp -d)
python3 -BS -m "$p.native" --work "$work"
spatial=$(mktemp -d)
python3 -BS -m "$p.spatial.native" --work "$work" --spatial "$spatial"
python3 -BS -m "$p.spatial.run" --work "$work" --spatial "$spatial"
```
