# Keeping private state improved the score at stock 32

29 December 2026 · [Plan](PLAN.md) · [Living assay](../living/METHODS.md) ·
[Roadmap D2](../../../../../../ROADMAP.md#d2-learning-within-one-lifetime)

At stock 32, keeping the controller's private state across two cue changes
gave **47 more correct choices and 63 more decisions reached** than clearing
it at each change. Both arms finished with 126 surviving copies. Both
predictions in the retrospective plan passed. With abundant food, the
intact arm reached nine more decisions but had one fewer survivor.

Extra time alone cannot explain the stock 32 result. On decisions that
both copies reached, the intact arm got **11 to 37 more right**. The
second window alone could still be a tie.

## Primary comparison

The two arms started with identical individuals and schedules. The intact
arm is called `switch` in the archive. Each origin's two starting
polarities have equal weight. Arm totals sum the copies. Each origin
contributes one win, loss or tie according to its summed difference.

| Stock 32 | Intact | Reset | Difference | Wins | Losses | Ties among 126 entrants | Ties among 512 assigned |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decisions reached | 12,767 | 12,704 | +63 | 5 | 1 | 120 | 506 |
| Surviving copies | 126 | 126 | 0 | 1 | 1 | 124 | 510 |
| Correct after change 1 | 1,303 | 1,273 | +30 | 8 | 2 | 116 | 502 |
| Correct after change 2 | 1,040 | 1,023 | +17 | 8 | 3 | 115 | 501 |
| Correct across both windows | 2,343 | 2,296 | +47 | 10 | 2 | 114 | 500 |
| Net energy | −8,083 | −8,309 | +226 | 9 | 4 | 113 | 499 |

The 384 populations lost by sampling and two individuals lost by entry
add 386 ties to each comparison and zero to both arm totals. The level
archive supplied 69 entrants from 256 origins and the order archive 57
from 256. Both received the same living assay. The labels identify
origin lists. Only the 126 entrants supplied live copies, 252 per arm.

Each window scores 16 scheduled opportunities after a change. Missing
choices count as misses. The 47 extra correct choices amount to 0.58
percentage points over 8,064 opportunities among entrants. A fatal
decision still counts as reached. Death on the final decision precludes
survival. Energy includes harvest, activity, movement and upkeep through
the final observed decision. Both arms lost energy in total.

## Sensitivity to the starting conditions

| Intact minus reset at 32 | Level | Order | Negative starting polarity | Positive starting polarity | Smallest origin effect | Largest origin effect | Drop largest |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decisions reached | +15 | +48 | −3 | +66 | −7 | +34 | +29 |
| Surviving copies | −1 | +1 | 0 | 0 | −1 | +1 | −1 |
| Correct across both windows | +24 | +23 | +21 | +26 | −5 | +12 | +35 |
| Net energy | +207 | +19 | +146 | +80 | −7 | +104 | +122 |

The extra time came from just five winning origins and depended on
starting polarity. The survival tie conceals a loss in one archive
and a gain in the other. Correctness and energy improved in both lists
and under both polarities. Dropping the largest contributor separately
for each measure left those gains positive.

| Stock | Decisions reached | Surviving copies | Correct across both windows | Net energy |
|---|---:|---:|---:|---:|
| 32, primary | +63 | 0 | +47 | +226 |
| Abundant | +9 | −1 | +11 | +63 |
| 8 | −15 | −1 | +2 | +88 |
| 16 | −38 | −2 | +5 | +137 |
| 64 | +69 | +2 | +11 | −65 |

With abundant food four origins gained time, four lost time and 504
tied. The largest gain was 11 decisions. Removing it changes the
total to −2. The 11 extra correct choices split +21 and −10 by
starting polarity. At stock 64 only three origins gained correct
choices and seven lost them. Removing a single gain of 16 changes
the total to −5. The positive correctness differences at 8 and 16
also change sign when their respective largest gains are removed.
These five stocks reuse the same origins.

## Comparing positions that both copies reached

The [follow-up plan](EXPOSURE.md) was written after the overall totals
were known. Compare the same scheduled decisions up to the shorter
exposure in each pair and each window. The counters give correct totals
without their order. For example, with 10 hits over 16 decisions and
only 12 reached by the other copy, between 6 and 10 of the hits must
fall in the shared positions. Apply that bound to both arms before
subtracting and summing. These ranges reflect the missing order of
choices. They carry no estimate of sampling uncertainty.

| Stock 32 | Shared positions | Intact only | Reset only | Correct difference on shared positions | Lowest bound after dropping any one origin |
|---|---:|---:|---:|---:|---:|
| First window | 2,866 | 26 | 0 | +11 to +18 | +3 |
| Second window | 2,170 | 29 | 14 | 0 to +19 | −4 |
| Both | 5,036 | 55 | 14 | +11 to +37 | +1 |

The prediction of a strictly positive lower bound in **each** window
failed. Across both windows 103 origins contributed shared positions.
Six had a definite gain, two a definite loss and four an unresolved
sign. The remaining 114 entrants tied, including 23 with no common
positions. The pooled difference was positive for both starting
polarities (+6 to +30 and +5 to +7). The level list gained 20 to 27
correct choices. The order list ranged from −9 to +10.

Of 252 entrant pairs, 244 reached the same number of decisions in
each window. Only 185 of those pairs, from 100 origins, reached any
post-change decision. These equally exposed pairs gained 14 correct
choices, with eight origins contributing nonzero differences. This
subset depends on outcomes and cannot replace the full comparison.

| Stock | First window | Second window | Both windows |
|---|---:|---:|---:|
| 32 | +11 to +18 | 0 to +19 | +11 to +37 |
| Abundant | −6 to +11 | +2 to +7 | −4 to +18 |
| 8 | +7 to +13 | −5 to −4 | +2 to +9 |
| 16 | +11 to +14 | −4 to +15 | +7 to +29 |
| 64 | −5 to +7 | −13 to −4 | −18 to +3 |

At stock 64 in the second window the fixed score rose by seven, yet
the intact copies got at least four fewer choices right on positions
both reached. Counting missed opportunities and comparing actions on
shared positions answer different questions.

## Scope and audit

Reset clears every private row at both changes. It can disrupt timing,
an old bias or a useful memory. Later choices can also reflect physical
differences caused by earlier actions. The isolated subjects could
neither reproduce nor transmit a controller. These results do not
establish acquired cue meaning, selection for retention or a lifetime
reproductive benefit. See the [fixed scent slope](../reference/README.md)
for a specific limit on interpreting these choices.

[Paired totals](paired.csv) cover every stock, origin list, denominator,
polarity and measure. The extreme counts show ties for each extreme.
`omit_max` and `omit_min` each remove just one origin. The [checks](results.json)
evaluate positive signs separately for each list and starting polarity.
The [reader](run.py) pins the plan and the living receipt, verifies both
input tables, checks all 7,680 energy ledgers and requires identical
archived counters for 1,280 intact and sham pairs. The original builders
checked the trajectories. This analysis uses only their public counters.

[Shared-position results](exposure.csv) cover the 126 entrants.
`equal_pairs` includes zero exposure and `equal_positive` requires
at least one common decision. The omission columns enclose the
results of every single-origin deletion. The [tests](test_benefit.py)
enumerate every binary hit sequence through length 16 and check the
bounds for all 23,409 possible pairs of counts.

Run from the repository root with Python's standard library.

```sh
m=examples.research.duet.autopilot.lifetime.benefit
python3 -BS -m "$m.run"
python3 -BS -m "$m.exposure"
python3 -BS -m unittest "$m.test_benefit"
```
