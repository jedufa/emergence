# Which advantages survive a stronger short-memory comparison?

29 December 2026 · [Plan](PLAN.md) · [Results and source digests](results.json) ·
[Roadmap](../../../../../../../ROADMAP.md#d2-learning-within-one-lifetime)

**In grouped conditions, 52 origins gained living energy when intact
scoring was compared with the latest reading alone. Only 21 of those
52 still gained against two readings. Five tied and 26 lost.** Keep
both controls in D2. Restricting the readout to two readings can itself
harm a controller. Beating it does not imply beating an even simpler
competitor.

## All second-panel entrants

This reanalysis uses the [D4 isolated transfers](https://github.com/jedufa/emergence/tree/5fbb4b28679a34d2a80c51bdbebe2c54cc256797/examples/research/duet/d4/data/second_panel).
Of 1,024 assigned origins, 863 died before sampling. The other 161
contributed 16 inherited controllers each. Four starting sites and
two maps give 128 copies per origin, schedule and rule. New copies
began with zero private state. No reproduction occurred. Grouping
held each rank for eight ticks. Interleaving changed it every tick.
The schedules match planned rank counts at each site over 192 ticks.
Actual exposure can differ.

Every comparison below is intact minus rebuilding private motor scores
from the two most recent energy readings, starting from zero at each
decision. The two maps are pooled within origin unless specified.
Living energy counts deaths as zero. Each row has 20,608 paired copies.

| Endpoint | Origin wins / ties / losses | Total difference | Range omitting one origin | Wins on both maps |
|---|---:|---:|---:|---:|
| Grouped living energy | 32 / 76 / 53 | −18,423 | −19,796 to −15,961 | 14 |
| Grouped survivors | 31 / 96 / 34 | −11 | −21 to 0 | 10 |
| Interleaved living energy | 52 / 73 / 36 | +8,618 | +7,220 to +9,486 | 34 |
| Interleaved survivors | 38 / 89 / 34 | +79 | +63 to +88 | 27 |

The sign of the pooled energy difference changes with the schedule.
Omitting all three original population survivors leaves −19,376
grouped and +7,488 interleaved. The copies are related and many
origin totals tie. The comparisons are descriptive.

### Four candidates and their counterexamples

Seven origins won on both endpoints on each map under grouping,
20 under interleaving, and **four under both schedules**. The table
shows their worst intact advantage over two readings across four
map and schedule combinations, separately for each endpoint. Each
cell compares groups of 64 copies. The two minima may be on
different maps.

| Origin | Minimum extra survivors | Minimum extra living energy | Original moving population survived |
|---|---:|---:|---|
| 1176716896 | 2 | 161 | No |
| 1180297833 | 1 | 35 | No |
| 1189257667 | 1 | 94 | Yes |
| 1189886953 | 2 | 51 | No |

After identifying these four, we applied the same eight strict
comparisons to the other controls. **None of the four** swept the
latest-only comparison. None swept silent output or the opposite
bite probe either. A single tie spoils a sweep. For instance,
1189886953 gained at least three survivors against latest-only on
every map and schedule but lost 651 energy on one combination.
Selecting only founders that persisted in the original environment
would also have missed three of the four. The findings cannot tell
whether any individual remembered which food was beneficial.
They support following unsuccessful populations and matching
the last two readings across different histories.

## Whole populations at high pressure

The [D4 expansion](https://github.com/jedufa/emergence/tree/5fbb4b28679a34d2a80c51bdbebe2c54cc256797/examples/research/duet/d4/data/expansion)
had 2,048 moving starts, 331 challenge entrants and 43 tested origins
selected by a circuit screen. Narrow and wide comparisons share
cases. The 152 placement records reduce to 86 distinct comparisons
after checking the overlap's resident counts and frame digests.
Each origin had two placements. Reproduction continued with mutation
frozen. A win here means any residents at tick 72,000 when the
other rule left none.

| Original population outcome | Placement | Intact only | Two only | Both | Neither |
|---|---|---:|---:|---:|---:|
| Survived | Original | 0 | 0 | 4 | 0 |
| Survived | Shifted | 0 | 0 | 4 | 0 |
| Extinct | Original | 0 | 3 | 0 | 36 |
| Extinct | Shifted | 1 | 2 | 0 | 36 |

The four original survivors alone conceal all six discordant
placements. These population endpoints and the earlier isolated
assays share some founders. Never add their assignment counts.

## Reproduce

Use the D4 data directory at the linked revision. The reader needs
Python 3.10 or later and the standard library. Run from the D2
checkout with D4_DATA set to that external data directory.

```sh
m=examples.research.duet.autopilot.lifetime.d2.two
python3 -BS -m unittest "$m.test_two"
python3 -BS -m "$m.run" "$D4_DATA"
```

The reader checks all 32 CSV digests and all computed counts against
the saved result. A separate SQL recount verified the expansion
occupancy split, transfer signs, totals and four candidate minima.
This reuses archived evidence and makes no new native run.

The separate inventory in results.json keeps each additional analysis
apart. Population entries list counts for intact only, two only,
both and neither. These cover pilot, discovery, replication, residual,
exceptional and the last_2 intervention on alternating rows alone.
Some residual and alternating cases reuse a founder and placement
with different interventions. Isolated entries list paired copies,
net extra survivors and net extra living energy. They cover portability,
the first predictability panel and the two loop studies by schedule
or rate. In the latent table, two is a header for a count bin.
A probe that varies the second reading alone does not truncate
older history. Neither enters this inventory.

In the isolated results, sign triples count wins, ties and losses
per origin. The latest-win subset conditions on winning against
latest-only for that same endpoint. Copy wins and losses count
individual paired outcomes. These can cancel within origin.
