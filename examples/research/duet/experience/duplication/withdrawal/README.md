# Removing inherited copy inputs repeatedly lost one population

Across the [512 growth triplets](../README.md), only two histories
were alive with all their original wiring and dead after removing
the remaining marked entries. We retested **both** on new fields.
They were selected for a large effect. The results describe those
particular histories.

| Original growth | Marked entries | Agents carrying them | Intact only | Removal only | Both | Neither | Adjusted p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Copy](data/case0.csv) | 1,673 | 287 | 15 | 0 | 0 | 1 | 0.00012207 |
| [Random signs](data/case1.csv) | 81 | 63 | 5 | 4 | 3 | 4 | 1 |

Under copy, population **3957669562** survived on 15 of 16 fields
intact. With its marked entries removed once at 57,600, all 16
copies died within 819 to 2,671 steps. On field 4019921796 the
intact population died as well. In population **3953802300** with
random signs, eight futures survived intact and seven after removal,
including four that survived only after removal.

The [plan](PLAN.md) fixed these keys and two paired tests after the
discovery. We regenerated each population from founding, repeated
its three original challenges and matched every summary field and
all five digests. We then changed only the food key of the challenge
and repeated the intact and removal conditions. All other rules,
including no new mutation, remained as before. Each [test](data/tests.csv)
uses only its own 16 new fields. No discovery field enters either test.

The first result shows dependence on **some consequence of retaining
these copied inputs together** in that history. Removing many entries
could alter several computations or break a combination with another
strand. This does not isolate a particular duplication, identify a
preferred choice or show that the copy rule makes success more likely.

## Replay

From this directory use Python 3.10+ and g++ with C++20 as in the
[parent replay guide](../REPLAY.md). The first command only checks
retained records. The remaining commands regenerate and compare
every field.

```bash
python3 -BS audit.py
work=$(mktemp -d)
python3 -BS replay.py "$work/results"
python3 -BS audit.py --data "$work/results" --record
diff -r data "$work/results"
```

The [driver](replay.py) adds a loop to a private build after all
ordinary outputs. Mode 1 copies, mode 2 uses random signs. Arm 0
is intact and arm 2 clears marks. Counts and terminal hashes use
the same definition as in the main panel. The paired files each
include all 32 trajectories, including the early failures.

## Which row accounted for the difference on the original field?

We then applied the [row plan](ROW_PLAN.md) to both original fields.
In the [table](rows.csv), unit numbers begin at zero. Operation 0
removes only the marks at that index. Operation 1 removes the marks
at every other index. Entries and agents count what was removed.
Unmarked material, including the rest of the same row, stays intact.

For the copy origin, **only the third row** (index 2) gave extinction
when its marks alone were removed and survival when its marks alone
were retained. Removing those 365 entries from 246 agents led to
extinction after 801 steps. Retaining them while clearing the other
1,308 left 505 agents. Removing the 729 marks in the next row left
512 agents. The number of affected entries alone does not explain
the outcome. Several positions produced both directions in the
random-sign population, including one with only seven marks.

Run `python3 -BS rows.py` to check the complementary counts and
unchanged controls. Add `--replay` to regenerate the two histories,
all 20 interventions and their endpoints. Two different builds
matched each discovery result and every observation and end hash.
These are positions in living descendants. The comparison groups
many physical entries and cannot identify one writing ancestor.

## The third row on the same 16 food fields

This [last check](FOLLOW_PLAN.md) reused the fields above. We knew
the outcomes for intact and full removal. Both controls reproduced
exactly on each field. We kept the original unmarked wiring in all
four treatments.

| Marked inputs removed at the switch | Entries removed | Fields alive |
| --- | ---: | ---: |
| None | 0 | 15/16 |
| All | 1,673 | 0/16 |
| Third row only | 365 | 0/16 |
| Every row except the third | 1,308 | 16/16 |

On field 4019921796 the intact population died, yet retaining only
the third row's marks among the original marked inputs gave survival.
Every other field gave survival both intact and with just this
group retained. No field survived without that group. The result
localizes the dependence to a group of inputs in one population
under these interventions. Its **physical third row** is distinct
from the **third energy reading** used in the other study.
Linking the two requires tracing how this particular wiring affected
decisions. No additional p value is assigned to these reused fields.

Run `python3 -BS follow.py` to check the [64 outcomes](follow.csv).
Arm 0 keeps all marks, 2 removes all, 3 removes the third row's
marks and 4 removes the complement. Use `--replay --jobs 8` to
repeat the simulation. Each job takes two fields, regenerates
the source, rechecks all five original hashes and compares both
repeated controls to the first field study. This replicates
computation on the same founder, never adds new founders.
