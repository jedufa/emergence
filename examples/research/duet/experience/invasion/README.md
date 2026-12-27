# More breeding children, less success when rare

**The extra tick of delay increased reproduction in pure populations but lost ground in direct competition.** The reverse change, restoring prompt feedback to a minority in a delayed population, met all three prespecified invasion criteria. The competition took place within surviving populations. All six arms finished with 512 individuals in the same 94 origins. In the two remaining origins no trained donor survived, and every recipient with the fallback blank circuit died out. Both starts count.

## Pure populations

| Per origin, 3,600 ticks | Prompt | Delayed |
| --- | ---: | ---: |
| Births | 20,439 | 20,857 |
| Breeding children | 16,235 | 16,996 |
| Gather attempts on spoiled sites | 74,069 | 85,937 |
| Spoiled nonempty gathers | 73,334 | 84,938 |
| Harvest earned | 1,762,555 | 1,688,693 |
| Harvest lost | 414,074 | 482,975 |
| Net harvest | 1,348,481 | 1,205,717 |

Delay produced **761 more breeding children** per origin (adjusted interval +654 to +866) and **142,764 less net harvest** (−154,585 to −130,344). Both changes occurred together in 93 of 96 origins. Delay also produced 40,152 additional births in total. Starting and final populations matched in every pair, so it produced exactly 40,152 additional deaths. The larger breeding count includes higher turnover. Net harvest measures signed food intake before metabolic costs and birth payments.

## Which timing rule spread?

The starting frequency was 6.25%, or 32 copies in 16 of 256 founders. The following comparisons pair each active switch with an inert marker in the same background.

| Minority in resident population | Terminal frequency | Copies | Carriers | Origins retaining a copy | Marked founder credits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Delayed in prompt | 0.53% | 5.43 | 4.75 | 21/96 | 68.40 |
| Neutral in prompt | 6.64% | 68.00 | 53.86 | 64/96 | 71.81 |
| Prompt in delayed | 36.03% | 368.96 | 252.00 | 91/96 | 71.80 |
| Neutral in delayed | 6.51% | 66.67 | 52.14 | 57/96 | 68.43 |

| Paired effect | Mean | Adjusted interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| Delayed frequency minus start, percentage points | −5.72 | −6.07 to −5.22 | 2 / 0 / 94 |
| Delayed frequency minus neutral, percentage points | −6.11 | −8.65 to −3.82 | 11 / 26 / 59 |
| Delayed copies minus neutral | −62.57 | −88.56 to −39.14 | 11 / 26 / 59 |
| Delayed founder credits minus neutral | −3.42 | −6.75 to +0.04 | 32 / 8 / 56 |
| Prompt frequency minus start, percentage points | +29.78 | +23.88 to +35.75 | 89 / 0 / 7 |
| Prompt frequency minus neutral, percentage points | +29.52 | +23.14 to +35.77 | 85 / 2 / 9 |
| Prompt copies minus neutral | +302.29 | +236.91 to +366.32 | 85 / 2 / 9 |
| Prompt founder credits minus neutral | +3.38 | −0.11 to +6.88 | 53 / 5 / 38 |

All three invasion comparisons favored prompt feedback and all three went against delay. Of the 96 origins, 55 favored prompt feedback in **both** frequency comparisons against the matched neutral markers. The founder credit intervals include zero. Frequency and copies carry closely related information here because every surviving world ended at capacity. No active or neutral marker reached fixation.

Selection in this setting favored a faster response even though a pure population using it produced fewer breeding children. This experiment does not identify what fraction of the advantage arose from better feeding, reproductive timing or interactions with other individuals. The tested starting dose, dominance rule, duration and environment all matter. A useful next test would vary starting frequency while keeping the same expression rule in heterozygotes in both directions.

## What changed in the competition?

Each of 96 sources supplied a new group of 256 founders sampled from its terminal population. Six worlds per origin shared that host, the native genes, circuit genes, risk draws and initial placement. Two worlds used one timing rule throughout. Four followed the same 16 randomly marked founders and their descendants, once with a neutral marker and once with the marker switching timing, in each background.

Both rules update a recurrent circuit with the sign of the acting individual's energy change. Under `own`, the next choice can use that sign. Under `delayed`, it becomes available one tick later. The extra delay applies to all changes, including reproduction fees. Neither the old no-recurrence mode called `immediate` nor new mutation was used. The switch is a supplied unlinked locus. One or two copies change latency. Reversing the direction gives dominance to the other timing rule in a separate experiment.

A founder credit counts one child for each marked founder parent. Each birth can award two credits. A breeding child is a distinct individual born in the recipient world who became a parent. The frequency is marked copies divided by twice the terminal population, zero after extinction. Absolute copies can rise with population growth even at constant frequency. Retention requires a living carrier. All 96 origins count in each comparison.

The [frozen protocol](PLAN.md) uses 20,000 common resamples of whole origins, with two-sided Bonferroni percentile intervals over ten comparisons. The same trained sources were used to motivate this study. New host placements test whether the original pattern persists given those sources. Independent evolution of the timing switch was outside the experiment.

## Reproduction and checks

Use commit `865f5019cb5a89537813cf041af5930b5d095578` with g++ supporting C++20 and Python with NumPy. From the repository root, point `PERSONAL` to the [original transfer panel](../PLAN.md). The optional first step regenerates that panel if needed. All output paths should be new.

```bash
P=examples/research/duet/experience
OUT="$HOME/w32-timing"
mkdir "$OUT"
PERSONAL="$OUT/personal.csv"
python3 -B "$P/confirm.py" "$PERSONAL" --jobs 3 > "$OUT/original-effects.csv"
python3 -B "$P/invasion/timing.py" replay "$OUT/replay.csv" --personal "$PERSONAL"
python3 -B "$P/invasion/timing.py" run "$OUT/timing.csv"
python3 -B "$P/invasion/timing.py" score "$OUT/timing.csv" > "$OUT/effects.csv"
python3 -B "$P/invasion/timing.py" arms "$OUT/timing.csv" > "$OUT/arms.csv"
```

The neutral implementation checks terminal native state, circuit chromosomes, hidden state, birth flags, decisions and harvest against the original rig. Complete replacement on the first old host also checks the opposite timing rule. The recorder tracks copies by individual ID across slot reuse. The pure rows have no marker, so their marker columns are filled with zeros.

All 192 old-host pure transfers matched the original 19 population, harvest and action counters. During setup an optional fee argument was added in the shared working directory. We stopped the first fresh-host attempt and reran the identical schedule from a separate archive of the frozen commit. All 114 rows already written matched byte for byte. Only the complete frozen run contributes to the estimates. Independent recomputation using bootstrap multiplicities matched all ten family intervals.

| File | Rows excluding header | SHA-256 |
| --- | ---: | --- |
| `replay.csv` | 192 | `136223728361541b6049c823c2d5acdf0f52ef2b26b8fa90769bab0c615effb2` |
| `timing.csv` | 576 | `5ffcab7fab5575938918ebb447d3d8e95f3fbdac69432f81d61eb60ec2b51433` |
