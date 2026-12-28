# Living agents can survive without sampling the changed rule

**The survival and feedback tradeoff persisted beyond the first four
individuals.** At stock 8, 146 switched copies reached the last scheduled
decision. Of those, 92 never gathered once. With abundant food, only
78 reached that decision, but all 78 gathered after each change.
Completing a schedule can give very different amounts of experience.

The [plan](PLAN.md) kept all 512 previously assigned worlds. Of these,
384 had already lost their population. We replayed all 128 preselected
individuals. Two were gone four ticks later at entry, leaving 126 for
live evaluation. We kept both losses as zero exposure. A copy below
means one of two initial cue polarities per sampled UID, **256 scheduled
copies per stock and arm**. Repeated copies share their origin.

## Surviving, choosing and receiving feedback

Each row uses the switched arm. Complete means every scheduled decision
was made, including a possible fatal last decision. Both actions means
the copy completed and both rested and gathered in the first 16 scheduled
opportunities after **each** of two changes. The last column also requires
both beneficial and harmful harvests followed by a surviving physical
update in each window.

| Stock | Complete | Alive at end | Complete without gathering | Both actions | UIDs with both actions in both polarities | Both actions and both feedback signs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 146 | 146 | 92 | 39 | 15 | 12 |
| 16 | 137 | 136 | 58 | 58 | 24 | 13 |
| 32 | 127 | 126 | 16 | 89 | 36 | 12 |
| 64 | 96 | 95 | 0 | 76 | 32 | 12 |
| Abundant | 78 | 75 | 0 | 51 | 18 | 29 |

Relative to abundant, 77 matched copies completed only at stock 8 and
nine only at abundant. Stock 32 gained 58 completions and lost nine.
The 89 copies using both actions at 32 represent 53 UIDs. The stricter
feedback requirement leaves 12 copies of 11 UIDs, with just **one UID**
meeting it under both polarities. Abundant leaves 29 copies of 20 UIDs,
nine meeting it under both polarities. [Paired counts](data/paired.csv)
and [individual records](data/branches.csv) retain the losses.

Stock changed the visible policy inputs while permitting the same harvest
size. At stock 32, 248 of 252 physically present switched copies made a
different choice from abundant. The first changed choice followed identical
physical feedback and can be reconstructed by changing just two stock
features. After that, movement, health and costs can diverge.

| Stock | Live decisions | Gather | Rest | Net energy | Deaths | Energy depleted | Health depleted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 13,417 | 805 | 11,213 | −5,624 | 106 | 51 | 55 |
| 16 | 13,215 | 1,416 | 10,320 | −6,339 | 116 | 67 | 49 |
| 32 | 12,767 | 2,858 | 8,406 | −8,083 | 126 | 79 | 47 |
| 64 | 11,567 | 5,538 | 4,912 | −9,735 | 157 | 112 | 45 |
| Abundant | 11,194 | 8,000 | 2,350 | −11,444 | 177 | 117 | 62 |

Energy includes physical harvest, activity, movement and upkeep. Death
conditions can overlap. At stock 32, positive intakes totaled 8,650
and negative intakes 8,538. Activity cost 4,361, movement 3,645 and
upkeep 189. Harvest alone hides most of the cost.

## Where a live assay could start

Use **stock 32 and abundant as complementary calibration conditions**
in a future assessment. The first exposed both actions frequently.
The second exposed both feedback signs more often among copies also
using both actions. Preserve the full assigned cohort and report
pre-existing energy bands. At 32 the predeclared groups behaved as follows.

| Entry energy | Scheduled copies | Complete | Both actions | Both actions and both feedback signs |
| --- | ---: | ---: | ---: | ---: |
| Below 48 | 70 | 29 | 19 | 5 |
| 48–95 | 128 | 55 | 40 | 3 |
| At least 96 | 54 | 43 | 30 | 4 |
| Lost before entry | 4 | 0 | 0 | 0 |

High reserves accompanied more exposure, yet only four of those 54
copies met the stricter criterion. Agents kept their existing reserves.
Differences between bands could reflect age or other entry conditions. Any confirmation
would need new assignments and an independently fixed design.

## What the controls showed

At stock 32 the cue-free and scrambled controls each had 91 complete
copies using both actions, compared with 89 in switch. Each correctness
column includes all 4,096 scheduled opportunities. Missing decisions,
movement and attack are misses.

| Arm | Correct after first change | Correct after second | Both actions |
| --- | ---: | ---: | ---: |
| Switch | 1,303 | 1,040 | 89 |
| Steady mapping | 1,316 | 1,024 | 77 |
| Scrambled consequence | 1,318 | 1,050 | 91 |
| Neutral cue | 1,395 | 1,088 | 91 |
| Reset | 1,273 | 1,023 | 89 |
| Sham | 1,303 | 1,040 | 89 |

Across all five stocks, resetting private state at each change affected
a subsequent choice in **157 of 1,280 scheduled pairs, spanning 25 UIDs**.
At 100 first differences the changed choice came immediately at a reset.
In 91 it switched directly between gather and rest. An additional
[score audit](data/reset.csv) confirmed that at every first difference
the physical inputs still agreed and the hidden-value signs explained
the changes in all seven scores. This establishes influence on action.
The controls do not establish learning of the mapping.

### Supplementary scent test

The [expressed gather-minus-rest scent weight](data/weights.csv) was
negative in 64 entrants, zero in 31 and positive in 31. In the switched
arm at stock 32, scoring each of 12,767 live states at opposite cue signs
changed the winner between rest and gather 1,461 times across 59 UIDs.
There were 468 low-rest/high-gather and 993 low-gather/high-rest pairs.
Another 2,083 had a move or attack at one or both signs. Across **all**
arms with an observed sign, 23 UIDs ever flipped in the first direction
and 47 in the second. None flipped in both directions. The neutral-arm
comparison uses two hypothetical signs and is [reported separately](data/scent.csv).
The [readout constraint](../reference/README.md) explains why reversing
the immediate fixed-state relation is structurally blocked.

Both native builds agreed for all 128 sampled histories, covering
374,161 live decisions and 6,300 calibration decisions per build.
These historical CPU probes share origins with earlier work. They add
no independent founding worlds or GPU results. See the [methods and
replay commands](METHODS.md) and [full breakdown](data/summary.csv).
