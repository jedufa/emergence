# Does one extra link help a seven-tick memory evolve?

**Two of 48 relay worlds survived the shock.** Neither had survived
from the same seed with blank extensions. Both failed when we replaced
the seventh sign at scoring. Just one of the two survived replacement
of the eighth sign. The result gives two examples under a deliberately
favorable mutation rule. It leaves the population-level survival effect
uncertain.

## What the simulation supplies

We chose this follow-up after the [seven-tick study](../seven/PLAN.md)
found no survivors. The [pilot plan](PLAN.md) preceded these new runs.
All 48 keys and all initial conditions are reused. The comparison is
exploratory. Its unit is the matched origin. Extra branches and millions
of decisions do not increase that sample size.

Start with prepared foragers, 30 energy and one blank unit on each
chromosome. The same artificial site sign can predict spoilage at that
site seven ticks later. A negative sign allows spoilage at 336 per 1,024
during 57,600 source ticks and 768 per 1,024 for the 14,400-tick challenge.
No controller can grow past twelve units.

In the older model, new units have only zero coefficients. In this model,
on every successful extension the new unit gets one +1 link from its
immediate predecessor. The new input and motor coefficients remain zero.
This makes a chain of delays easier to build. It deliberately supplies
part of the timing mechanism. The other chromosome may already have nonzero
motor weights at the same position, and later point changes may create or
remove functional links. Sensor and action connections must still evolve.

[world.cpp](world.cpp) identifies the transmitted strand by the same
parent and counter choice as [growth](../growth/genome.hpp), makes the
edit only on its extension and expresses the newborn once more from zero
state. It checks the number of relays against accepted additions every
window. Founders, failed attempts, earlier positions, deletions, silent
size counters and native policy mutations are unchanged.

## Matched comparisons

Every origin reached the risk increase under both rules. At tick 57,600,
the mean of each population’s expressed width was 5.04 units with relays
and 3.82 with blank additions. Corresponding silent widths were 4.67
and 4.47. The mean fraction of living agents with a structural path
spanning at least seven readings rose from 2.15% to 17.84%. Such paths
can cancel or fail to influence the winning action.

The paired probe compares signs at age seven with current inputs held
fixed. Count gathering only after a safe sign minus gathering only after
a risky sign, divided by all probes. Include movement between sites.
Each origin had probes in the final three mild windows combined.
With relays, 30 origins were positive, 12 negative and six tied. With
blank additions the counts were 10, seven and 31. The mean individual
origin response rose from +0.00053 to +0.00726, with 30 paired increases,
16 decreases and two ties. The relay median was only +0.00009. The probe
measures decision sensitivity even where the sign no longer predicts
the hazard after movement.

| Challenge | Blank survivors | Relay survivors | Blank mean breeders | Relay mean breeders |
| --- | ---: | ---: | ---: | ---: |
| Intact | 0 | 2 | 48.9 | 786.1 |
| Keep six, repeat oldest | 0 | 0 | 47.1 | 55.5 |
| Keep six, reset earlier state | 0 | 0 | 47.9 | 52.6 |
| Replace sign seven | 0 | 0 | 48.1 | 52.2 |
| Replace sign eight | 0 | 2 | 48.7 | 865.8 |

Each cell uses the same 48 starting keys. Breeders are distinct children
born and reproducing within one counting window, summed over four
challenge windows. The two intact survivors contributed **34,803 of the
37,734** relay breeders. Median intact counts were 56 with relays and
47.5 with blank additions. Intact relay counts exceeded the blank counts
in 27 origins and fell below them in 21. Against sign-seven replacement
the paired relay counts increased in 23, decreased in 12 and tied in 13.

## Conditional examples

Selected by survival, using zero-based indices. Each entry pools all
eligible probes from source windows 22–24 or intact hard windows 1–4.
The denominators are decisions, often repeated within the same family.
The depth columns count agents with paths of seven or more units.

| Index and seed | Mild response | Hard response | Mild final depth | Hard final depth |
| --- | ---: | ---: | ---: | ---: |
| 0 · 3440000009 | +13,991 / 186,721 = +0.07493 | +86,687 / 343,568 = +0.25231 | 366 / 512 | 512 / 512 |
| 27 · 3441272006 | +5,944 / 186,340 = +0.03190 | +76,438 / 266,870 = +0.28642 | 235 / 512 | 512 / 512 |

* **Index 0** died after 1,111 hard ticks with sign seven replaced. It
  finished all 14,400 hard ticks with 512 alive when sign eight was
  replaced. Its intact challenge produced 17,656 breeders.
* **Index 27** died after 1,174 and 1,724 hard ticks under the seventh
  and eighth replacements respectively. Its intact challenge produced
  17,147 breeders.
* **Index 19**, seed 3440895118, had a mild response of +0.05413.
  It died intact after 2,023 hard ticks and with the seventh replacement
  after 766. The eighth replacement instead ended with 481 alive.

These replacements substitute an independently keyed fair sign, sometimes
equal to the original. The eighth substitution can reach fewer agents.
Both interventions permit later changes in actions, mating and selection.
Mutation remains active. A higher hard-phase response can reflect who
survived and reproduced. Equal totals under intact and eighth replacement
hide opposite outcomes for two of the origins. There is no demonstration
here of a universally useful lag, learning within a lifetime or a robust
advantage across seeds.

## Reproduce

From the repository root with Python 3.10+ and g++ supporting C++20, set
`baseline` to the path to the completed seven.csv containing both original
ceilings. Use a new directory. Neither the tests nor rescoring run extra
worlds.

```sh
d=examples/research/duet/experience/relay
out=$(mktemp -d)
python3 -B "$d/test_relay.py"
python3 -B "$d/study.py" "$out/relay.csv" --jobs 4
python3 -B "$d/study.py" "$out/relay.csv" --check
python3 -B "$d/score.py" "$out" "$baseline"
python3 -B "$d/score.py" "$out" "$baseline" --check
```

[score.py](score.py) uses the [original validator](../seven/study.py)
for the complete archived table and the new table. It rejects missing,
extra and misordered records. It uses only ceiling 12 for comparisons.
`origins.csv` pairs the 48 origins across rules by key, and
`comparisons.csv` reports both means, the paired mean difference and
wins, ties and losses. A win means the first value was larger.
Ratios with no denominator are zero.

The new table contains 2,112 window rows. All 48 trajectories passed
validation without simulation failures or retries. The synthetic test
checks that the new link propagates a delay with no motor output, and
that a hypothetical later motor mutation can expose it. The integrity
test rejects missing, extra and duplicated windows.
