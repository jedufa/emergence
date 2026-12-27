# How much clearance is already available?

**Exploratory replay.** Changing the original founder placement alone sometimes let a transferred population persist for 7,200 ticks under ordinary W32 clearance. Letting waste spread to neighboring sites gave a much more consistent rescue. With the strongest tested transport all 14 available donor populations persisted. Each added at least 1,939 recipient-born individuals who became parents in the last 450 ticks.

## Matched screen

Reuse the first 16 [panel](../PLAN.md) origins, including the two without donors. Replay the sequential curriculum, clone each fresh whole-genome transplant and change only the indicated recipient condition. Both mutation rates are zero. Recombination continues. The hard source and both baseline recipients at tick 1,800 matched all 17 counters in the locked data, 48 records in total.

| Recipient condition | Alive at 1,800 and 7,200, out of 16 |
| --- | ---: |
| Extra clearance every tick, as in training | 14 |
| Ordinary, original placement | 0 |
| Ordinary, isolated adjacent pairs | 2 |
| Ordinary, compact block, 2×2 squares, separated rows or spaced grid | 1 each |
| Ordinary, five fresh placement shuffles | 1, 0, 0, 2, 1 |
| Transport divisor 64, 32, 16, 8, 4 | 3, 8, 10, 11, 14 |
| Transport 8 or 4, scramble either A or B alone | 0 each |

All survivors at 1,800 also survived at 7,200. Under ordinary clearance the original placements died by tick 1,742. Five designed layouts rescued six transfers across only two origins. Five fresh shuffles rescued four transfers across two origins. Origin 840019652 survived **every** designed layout. These are repeated measurements on the same hosts. There is little evidence that one shape is special.

The placement changes touch only position and occupancy at founding. Transport uses the original placements. It adds one environmental rule outside the engine. Before ordinary clearance, each horizontal and vertical pair exchanges `floor(abs(waste_i - waste_j) / divisor)` units from high to low, simultaneously on the torus. This conserves waste exactly. A divisor of at least four bounds total outflow by the local stock. At four, a checkerboard can oscillate, so this endpoint deserves a stability check. The effect also appeared at weaker transport. No policy, food supply or reward changes were introduced for the rescue.

## Why redistribution matters

For each active tick the whole-world identity verified by the replay is

```text
change in waste = live actors + gross uptake − native clearance − extra clearance
```

Gross uptake includes spoiled food. Native clearance removes one unit per nonempty waste site. An occupied site usually pays for its next unit of waste with its entire local clearance. Continued harvest leaves a surplus. Each 32 units remaining after clearance reduce local potential growth by one, down to zero. At 512 actors, even perfectly distributed waste leaves room for at most 512 units of mean uptake per tick without accumulating waste or reaching a saturation cap. The replay checks every site's food and waste budget each tick and rejects unaccounted clipping.

Over the first 180 ticks all 14 donor hosts were still alive in both conditions. Ordinary clearance removed **117.4 units per tick at vacant sites**. Transport at divisor four raised this to **474.7**. The fraction of decisions starting on sites with zero food after the native update fell from **26.5% to 3.3%**. The food stock across the whole map can be misleading when much of it is far from occupied sites.

Across ticks 1,801–7,200, the same 14 origins produced the following means per active tick.

| Treatment | Actors | Gross uptake | Native removal | Of which vacant | Extra removal | Waste change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Extra clearance | 512 | 573.92 | 520.18 | 55.06 | 565.65 | +0.09 |
| Transport 4 | 512 | 482.69 | 994.57 | 482.58 | 0 | +0.12 |

At divisor four, scrambling either signal alone while preserving site-time hazards led to extinction by tick 501. These checks and the fresh placement shuffles were added after seeing the initial screen. The donors evolved with extra clearance, and this experiment tests transfer to a changed environment. Evolution from scratch, indefinite persistence and generalization to fresh origins remain open.

## Reproduce

From this directory with C++20, Python, NumPy and pytest, use the existing full panel CSV and a new output directory.

```bash
python3 -m pytest -q test_ecology.py
python3 screen.py /path/to/locked.csv /tmp/duet-ecology --jobs 2
python3 screen.py /path/to/locked.csv /tmp/duet-ecology --score-only
```

The raw per-origin files feed `observations.csv`, `summary.csv` and `late.csv`. Summaries show all 16 origins and the donor subset separately. Tick and decision rates pool their denominators. Counters start at transplant and freeze at extinction. New breeders and waste change use the interval since the preceding snapshot. The late table uses the final 5,400 ticks and reports the smallest breeder increment in the final 450 ticks. Blank rates have no active ticks. The marginal food cost holds the prior state and cap fixed and removes just this tick's waste penalty in the accounting calculation.
