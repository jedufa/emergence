# The fourth balance mattered most when the newest two were equal

**Changing the fourth reading only when A equaled B killed the population
on all 12 new food fields.** Changing it only when A differed from B
left survivors on 11 fields. The exception died after 9,603 steps.

## One population, 12 fresh tests of the food field

This study follows the [older-reading comparison](../README.md) for
origin 3869184017. We reproduced the 337-agent population at 72,000,
with no new mutation and the third-most-recent balance already replaced
with the second during scoring. We kept that treatment, high risk,
personal charges and normal inheritance for another 14,400 steps.
Every comparison starts from this one selected history.

A and B refer to the latest and immediately preceding genuine energy
balances. D and E refer to the fourth and fifth. D→E means supplying
the older E in place of D for scoring when both exist. The observer
checks A and B at each decision, including new descendants. A tie here
means an unchanged balance. Neither the stored history nor the actual
memory update is edited.

| Fields | Baseline | D→E always | D→E only if A=B | D→E only if A≠B |
| --- | ---: | ---: | ---: | ---: |
| Four previously inspected | 4/4 | 0/4 | 0/4 | 4/4 |
| Twelve fresh | 12/12 | 0/12 | 0/12 | 11/12 |

The [forecast](PLAN.md) for each field was survival under baseline
and unequal-only substitution, extinction under both other conditions.
The [full results](data/outcomes.csv) agree on 11 fresh fields.
On **3770041536**, the baseline ended with 366 agents. Each other
branch died. Unconditional substitution lasted 1,198 steps, ties-only
1,753, and unequal-only 9,603 despite 9,619 births. The remaining
unequal-only populations finished with 162 to 376 agents.

Both [paired tests](data/tests.csv) use the 12 fresh fields only.
Compared with ties-only, baseline had 12 wins and no losses. The
unequal-only condition had 11 wins, no losses and one joint failure.
The two-sided exact sign tests gave **0.0009765625 and 0.001953125**
after multiplying each p by two. They reuse one population and share
a comparison arm. They address food variation conditional on that
history. They give no estimate of how often unrelated founders acquire
this strategy.

## What changed in a single decision?

The [earlier census](../../exceptions/README.md) suggested that E−D
often settled the rest versus gather memory vote when A−B vanished.
On every 19th baseline tick at offset seven, we compared the actual
choice with D→E at the same updated site and action key. The following
[matched probes](data/probes.csv) cover the 12 fresh fields. Counts
include only decisions with sufficient age and width. Repeated
decisions by the same agent are dependent observations.

| Actual balances | Eligible probes | Scores changed | Choice changed | Changed to rest from gathering |
| --- | ---: | ---: | ---: | ---: |
| A=B | 2,566,543 | 717,762 | 383,830 (14.96%) | 354,075 |
| A≠B | 914,590 | 128,898 | 31,044 (3.39%) | 16,279 |

Unchanged balances were more frequent, and the substitution changed
a larger fraction of choices in that group. Overall, 92.5% of the
414,874 altered choices followed an unchanged balance. The result
fits a role for older readings when recent ones coincide. E−D is
one part of a circuit feeding seven competing actions. A substitution
can also change the strength of the vote without reversing its sign.

The [separate histories](data/episodes.csv) reinforce a limit of the
comparison. Ties-only branches died within 849 to 2,595 further steps
on the new fields. All 249,978 of their substitutions where D differed
from E changed scores. Unequal-only branches had much more time at
risk. They accumulated 1,812,840 score changes across 2,991,389
unequal D and E values. Raw totals do not hold exposure constant.

## Checks and commands

The [driver](run.py) builds disposable CPU copies. The [condition](condition.hpp)
partitions eligible observations and the baseline probes. We retained
[284 windows](data/windows.csv), including extinctions, for the common
history and 64 continuations. Variant 0 is baseline, 1 unconditional,
2 ties only and 3 unequal only. The new `possible` columns count
opportunities on each side before applying the gate. `available`
counts selected opportunities and `older_scores` counts changed action
score vectors relative to the existing C→B intervention. Baseline
probes ineligible for D→E cannot change and fall outside both groups.

The [verifier](verify.py) reconstructs the [record hashes](data/records.json),
checks both tests and matches the eight earlier baseline and
unconditional histories. All 1,074,906 continuation births across the
16 fields had both copies checked and zero new mutations. The first
main and first alternate compilers were killed before producing any
worlds. Identical retries succeeded. The alternate mating and
temporary-history implementations reproduced every window and
frame on the original field and first fresh field.

Run from the repository root with Python 3.10+ and g++ with C++20 on
little-endian Linux. The first two commands use the retained data.
Choose new output folders for both simulations.

```bash
d=examples/research/duet/experience/filters/inheritance/outputs/older/ties
python3 -BS "$d/verify.py"
python3 -BS -m unittest examples.research.duet.experience.filters.inheritance.outputs.older.ties.test_ties
python3 -BS "$d/run.py" raw-ties --jobs 4
python3 -BS "$d/run.py" raw-ties-alt --alt
python3 -BS "$d/verify.py" --raw raw-ties --alt raw-ties-alt
```
