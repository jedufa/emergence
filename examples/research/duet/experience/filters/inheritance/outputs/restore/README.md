# Restoring the real fourth reading killed one population

Of the 14
populations that previously survived using C in place of D, **13 survived
all four continuations**. In the remaining population restoring D at a
particular group of outputs led to extinction in both tests. Both runs
keeping C at those outputs ended with 512 agents. This was the focal
prediction made in the [plan](PLAN.md) after examining earlier survivors.

## Why this population

A is the latest energy reading, B is second, C third and D fourth.
At the risk increase, the population with seed 3865815913 contained
both C−B and D−B wiring. Two copies of the same population faced the
same field with new mutations disabled. One used real inputs. By
72,000 all 512 living agents had C−B. The other scored using C in
place of D. Its 512 living agents all had D−B and none had the three
original exact target patterns. Under that substitution the D−B
output can express C−B. See the [earlier measurements](../../../../origin_link/no_new/census/README.md).

We took that second population and all 13 other surviving populations
from the same substituted arm, reproduced them from zero and forked
at 72,000. We retained the high risk, personal costs, real memory
updates and ordinary reproduction, with new mutations still off.
We let scoring use the true D or the substituted C separately at
the exact D−B outputs and all remaining outputs.

## Focal case at 86,400

| D−B outputs | Other outputs | Living agents | Last completed step | Births since 72,000 |
| --- | --- | ---: | ---: | ---: |
| Real D | Real D | 0 | 78,432 | 2,882 |
| Substituted C | Substituted C | 512 | 86,400 | 43,142 |
| Substituted C | Real D | 512 | 86,400 | 42,975 |
| Real D | Substituted C | 0 | 77,015 | 3,968 |

These outcomes follow the predicted pattern. The detailed
histories within each pair differed. The two
extinctions came at different times. Both surviving endpoints
retained D−B in all 512 agents but had different state digests.
Measurements outside the audit counters differed within each pair.
In the other 13 populations, only 3864122070 preserved both pairs
of histories and frames exactly. See [all patterns](data/patterns.csv)
and [branch totals](data/episodes.csv). The four digits in each
pattern give survival in table order.

The fourth substitution had been useful as a nearby comparison.
This result shows why such a control can itself shape selection.
The same initial population could survive with real inputs from
the beginning. After 14,400 steps of scoring with the altered input,
returning to that original scoring rule caused extinction on the
observed field. We did not estimate how often this would happen
elsewhere or identify a unique action responsible.

## Check the records

The [verifier](verify.py) reproduces the table from 616 windows.
For raw replays it checks the exact source and 72,000 frames against
the original study, then checks terminal populations, true histories
and inherited sequences. It verifies all four original fourth-reading
windows, every output partition, zero mutations, transmission counts
and payment accounting. For the focal alternate run it checks the
entire file inventory byte for byte. The two initial attempts to
compile the alternate driver were killed before producing any
observations. After compressing earlier scratch records and verifying
their checksums, the same compilation and simulation succeeded.

Run from repository root with Python's standard library. The last
three commands require a C++20 g++ compiler and new output directories.

```bash
d=examples/research/duet/experience/filters/inheritance/outputs/restore
python3 -BS "$d/verify.py"
python3 -BS "$d/run.py" raw-return --jobs 3
python3 -BS "$d/run.py" raw-return-control --alt
python3 -BS "$d/verify.py" --raw raw-return --alt raw-return-control
```
