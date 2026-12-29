# Two returns break the apparent distance limit

29 December 2026 · [Registration](OFFSETS.md) · [Results](offsets.json) ·
[Original ranking](RANKING.md)

Two different reappearances could be seen from **five steps away**
within 120 ticks. The original observation of zero returns beyond four
steps depended on which tick began the windows. The prediction of a
distant hit at a different start time passed. The preference for
nearby carriers held for every one of the 120 offsets.

Using every eligible start tick gives 14,281 windows. Their **overlap**
means one return can appear in as many as 120 forecasts. They cover
436 distinct gap closures. The 36,465 positive observations are
repeated views of those same events.

| Observation | 120-tick starts at original offset | All offsets |
|---|---:|---:|
| Windows with both a hit and a miss | 89 | 10,494 |
| Starting no more than four steps apart | 2,108 | 252,367 |
| Hits among them | 309 | 36,456 |
| Starting farther apart | 972 | 117,314 |
| Hits among them | 0 | 9 |
| Distinct returns seen from farther apart | 0 | 2 |
| Greatest starting separation for a hit | 4 | 5 |
| All-carrier ranking | 71.50% | 72.72% |
| Within-four ranking | 84.36% | 84.68% |

The nine distant hits were at nine offsets. The within-four ranking
beat the abundance ranking by 10.73 to 12.98 percentage points across
offsets. The pooled score weights each within-window hit and miss
comparison once. None of the shifts is an independent replication.

## Checks

At every tick the risk set from earlier sightings matched the one
from complete occupied intervals. A four-step flood through the
periodic neighbors agreed with the direct distance calculation for
all hits and all original-phase controls. All original phase summaries
matched, including alternative rankings and omitted cases.

```sh
m=examples.research.duet.autopilot.lifetime.retention.parentage.assembly.access.window.population.local
python3 -BS -m unittest "$m.test_offsets"
python3 -BS -m "$m.offsets" --work "$work" --observations "$observations" --spatial "$spatial"
```

Use the same [historical directories](README.md#reproduce).
