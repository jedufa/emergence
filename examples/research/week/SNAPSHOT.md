# Read a live week campaign

The reader is for the two-horizon GPU campaign pinned to `05e90fb`. Run it from a separate checkout containing `snapshot.py`, on the computer with the result files. Leave the launcher's cached checkout unchanged. Python 3.10 or later is sufficient. The reader uses one CPU process and disk reads. The GPU campaign can keep running.

## A balanced first look

From the separate checkout's repository root, check progress and read the first 1,024 cycles once at least 1,048,576 worlds are committed.

```bash
bash "$HOME/start_emergence_week.sh" --status
python3 -B -E -s examples/research/week/snapshot.py --cycles 1024
```

Open `~/w32-read-1024/report.md`. The smaller `scope.txt` describes the exact prefix. The shareable `snapshot.zip` contains those two files and three aggregate tables. Keep the original raw chunks and launcher metadata. The campaign produces its own `week_summary.zip` at a clean stop.

For a custom location, give the reader the same results root as the launcher and choose a **new** directory outside that root and the launcher cache.

```bash
python3 -B -E -s examples/research/week/snapshot.py \
  --root "$HOME/.local/share/emergence/w32-week" \
  --output "$HOME/week-first-4096" --cycles 4096
```

One cycle covers all 64 settings once. Each origin has 16 matched worlds. The two observations follow the same population. The reader always starts at world zero. It checks the campaign revision, schema, plan and analysis source hashes, then verifies complete chunks through the requested boundary. A chunk crossing that boundary is validated in full, but only the requested rows count. The fingerprint covers the selected CSV rows without headers. Newer chunks are outside this assessment. If there are too few committed worlds, wait and rerun. Investigate validation failures before interpreting output.

## What the counts mean

| Committed worlds | Cycles or origins per setting | Use |
| ---: | ---: | --- |
| 8,192 | 8 | Check execution and coverage. All directions are sparse. |
| 65,536 | 64 | First possible direction labels. At least 20 differences must be nonzero. |
| 1,048,576 | 1,024 | Screen broad patterns, especially whether training populations survive to the test. |
| 4,194,304 | 4,096 | Halve typical interval widths compared with 1,024 origins. |
| 25,399,296 | 24,804 | Estimate smaller differences and uncommon outcomes more precisely. |

All starts count. A crossover requires the intact population to trail the best simple alternative early and lead it late on cumulative breeding children, both with adjusted direction labels. The best simple alternative is chosen with hindsight separately per origin and horizon. The second count asks whether the intact arm beats erasure, inversion and unrelated new cues on late test-born breeding children after common training. The joint count requires both patterns in the same setting. Inspect `contrasts.csv` for effect sizes, uncertainty and ties. Check `arms.csv` for survival and `marker_survival.csv` for survival differences that may explain apparent marker spread.

These are descriptive screens for a supplied memory mechanism. The adjustment covers 9,088 comparisons at one look. It does not account for repeated looks or decisions based on observed effects. Keep the compute budget independent of results. An early stop for resource limits leaves exploratory evidence. Test promising findings with fresh origins.
