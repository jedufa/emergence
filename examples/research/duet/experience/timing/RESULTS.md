# Two unbroken paths through a different timing rule

All 24 established populations at the two reduced gains replayed their
first 57,600 ticks exactly. All survived both second mild schedules to
115,200. **Two** then survived alternating high risk, each after prior
exposure to alternating low risk. Both started with the original W32
founder row and no added memory loci. They used constant 1 throughout.

This [conditional study](PLAN.md) at 021e0fc included the five living
constant-0 and nineteen constant-1 sources from [2,048 matched starts
per condition](../bias/RESULTS.md), regardless of the previous challenge.
Each population entered both subsequent schedules. The 24 origins are
reused. The two selected examples are retrospective.

| High-risk comparison at 129,600 | First alive | Second alive | Wins | Losses | Ties | Adjusted exact p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Alternating, switched vs familiar training | 2 | 0 | 2 | 0 | 22 | 1 |
| Ordinary, familiar vs switched training | 7 | 4 | 4 | 1 | 19 | 1 |
| Alternating after switch, intact vs two readings | 2 | 0 | 2 | 0 | 22 | 1 |
| Alternating after switch, intact vs third substituted | 2 | 0 | 2 | 0 | 22 | 1 |

**None of the four tests passed.** Survival on the switched path is
possible. These data cannot establish a general advantage of previous
exposure or of using a third balance across these populations.

The last three windows of ordinary continuation averaged +0.197 signed
response across origins, with 793,781 matched probes and 170,218 changes
of action. In the switched group the corresponding figures were +0.061,
767,931 and 53,316. The probe tests different ages under the two regimes.
Per-origin results are in [responses.csv](responses.csv).

| Seed | Alternating pre-shock response | Final alive | Depth ≥ 3 | Births | Longest ancestry |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3312321937 | +0.502 | 460 | 457 | 377,075 | 1,597 |
| 3350172442 | +0.510 | 512 | 510 | 392,343 | 1,496 |

The first survived the ordinary challenge too after either training.
The second survived only alternating risk after the switch. Both died
within 1,726 ticks of the shock with two readings or a substituted third
balance. We regenerated each intact history from founding, **without**
running another arm, selecting parents, or importing a population.
All 52 measurement rows in each solo run matched the corresponding panel
path. This is a different schedule from the original 72,000-tick result.

```bash
python3 examples/research/duet/experience/timing/replay.py
python3 examples/research/duet/experience/timing/replay.py --other
```
