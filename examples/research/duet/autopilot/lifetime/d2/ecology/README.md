# The last bad meal reveals only some users of earlier experience

29 December 2026 · [Join plan](PLAN.md) · [Compact rows](joined.csv) ·
[Counts](results.json) · [Original D4 study](https://github.com/jedufa/emergence/tree/3e9138ba998dc0c1a3cad4e2dbbbc92ab200fe6d/examples/research/duet/d4/data/discovery/individuals)

**The immediate test found three individuals. All three also changed
their behavior when older readings were removed. Yet the same test
missed most individuals whose behavior depended on older readings.**
This is an overlap between two different interventions. Neither is
a ground truth label for learning.

## The same subject, two questions

The original D4 study isolated 624 subjects from 78 entering
populations, representing 41 founders across four ecological arms.
For each decision after a survived harmful intake, its score audit
asked what would change if that one intake had the opposite sign
in the last private update. All other inputs stayed factual.
Four choices changed on 3,201 occasions, in three individuals
from three founders.

The separate path tests kept the latest reading and recomputed
motor memory from that reading alone. One intervention applied
throughout the branch, another only after harmful intake. Both
branches could subsequently develop different histories. A third
intervention after movement produced no action change. Sham
reproduced the intact trajectories.

Each row classifies subjects by their furthest response to **any**
immediate private probe. The rightmost columns count subjects with
a changed action anywhere in an intervention branch.

| Immediate response | Subjects | Opportunities | Latest only | After harm only |
|---|---:|---:|---:|---:|
| No probe occasion | 282 | 0 | 25 | 0 |
| No value changed | 237 | 2,187 | 3 | 1 |
| Value changed, signs unchanged | 87 | 808 | 16 | 6 |
| Signs changed, scores unchanged | 1 | 9 | 0 | 0 |
| Scores changed, same action | 14 | 156 | 8 | 1 |
| Action changed | 3 | 41 | 3 | 3 |
| Total | 624 | 3,201 | 55 | 11 |

All 11 with different paths after harm also had different paths
with the continuous intervention. Restricting to the 342 subjects
with at least one opportunity, the immediate private probe found
just **3 of 30** latest-only path changes and **3 of 11** harm-only
path changes. The other 25 of the original 55 never faced the
immediate test at all. The prediction held in both denominators.
Changing only the current energy feature affected a winner in seven
subjects. Changing both pathways did so in ten.

## A changed decision can still hurt

Count intact minus intervention end energy with zero for deaths.
Totals use only the selected isolated branches. Survival differences
refer to subjects alive after 128 ticks.

| Intact compared with | More energy | Less energy | Net | Survival gains / losses | Net omitting any one founder |
|---|---:|---:|---:|---:|---:|
| Latest only | 9 | 12 | +70 | 2 / 2 | −157 to +179 |
| Latest only after harm | 2 | 4 | +3 | 1 / 1 | −86 to +95 |

Among the three immediate responders, intact never ended with more
living energy. Against each comparator one ended with less and two
tied. The net differences were −80 and −5 respectively. That small
set gives no general estimate. Across all exposed subjects, intact
minus latest-only was −82, versus +152 in unexposed subjects.
Exposure was determined from the intact history. Differences between
these groups do not estimate the effect of suffering harm.

This argues for keeping both an immediate sign probe and a longer
history intervention in D2. Using the first to screen entrants to
the second would exclude many responsive individuals. Preserve all
assignments and assess utility independently.

## Verify the join

The default reader uses the published compact rows. The last
command also checks the three original files at the exact linked
commit, using that checkout's absolute directory as D4. It checks
all five paths per subject, the signed audit, survival counts, net
directions, sham and the zero-for-death convention. The source join
uses seed, ecological arm, slot and identity. The compact view
numbers founders by sorted seed and omits the original identifiers.

```sh
m=examples.research.duet.autopilot.lifetime.d2.ecology
python3 -BS -m unittest "$m.test_ecology"
python3 -BS -m "$m.run"
python3 -BS -m "$m.run" --source "$D4/examples/research/duet/d4/data/discovery/individuals"
```

This reanalysis uses existing public measurements. It neither reruns
the D4 simulator nor changes its branch, assignment schedule or results.
