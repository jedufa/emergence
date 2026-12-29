# Retention in two living populations

[Protocol](PLAN.md) · [Starting slots](population.csv) · [Paired futures](futures.csv) · [Results](results.json)

Keeping the stronger memory through a blank increased the chance of
having living family members 1,791 ticks later in **both selected
residents**. Each comparison passed the registered .025 threshold.

- In 12000095, 367 of 2,048 families remained with retention (17.92%)
  against 312 with resetting (15.23%). Only retention survived in 255
  pairs and only resetting in 200. Both survived in 112 and neither in
  1,481. The difference was 2.69 percentage points (paired p = .01127).
- In 12100096, 166 of 2,048 families remained with retention (8.11%)
  against 127 with resetting (6.20%). Only retention survived in 135
  pairs and only resetting in 96. Both survived in 31 and neither in
  1,786. The difference was 1.90 percentage points (paired p = .01225).

Mean family size at the horizon rose from 3.04 to 3.93 and from
0.64 to 1.22. Mean peak size rose from 7.81 to 8.82 and from 3.89 to
4.58. These averages include all starts. In the earlier isolated test,
slightly fewer individuals survived with retention. The two studies
use different lifetimes, starting conditions and survival measures,
so this comparison cannot explain that difference on its own.

## What changed

At tick 262144, pick the first living slot with the exact controller
from the [single-life comparison](../RETENTION.md). Mark that one
resident and inherit the mark through every birth. All other residents
start unchanged, including any with the same table. Both copies keep
the marked individual's current energy, private state and pending gap.

Both picked residents happened to be in the strong state with no
pending gap. Slot 84 in 12000095 had 126 energy, just below the
reproduction threshold of 128. Slot 14 in 12100096 had 63. These
different starting conditions are why we compare variants within
each population and report the two estimates separately.

On a refused blank in the strong state, `reset=0` keeps that state
and `reset=1` writes zero. In 12000095 the natural controller clears
state 2. In 12100096 it retains state 6. This edit can affect visits to
the state after other histories. Descendants still mutate, so a marked
family can survive without retaining the transition.

The two members of each pair start with identical random streams.
They can use different numbers of draws after their paths diverge.
Terminal size includes the marked resident if still alive. Peaks include
the starting count of one. A family that vanishes cannot return, so
the simulator stops at that point and scores zero at the horizon.

## Reproduce

From the repository root with Python and a C++17 g++ installed, run

```sh
study=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.confidence.richer.gapfork
python -m "$study.generate" --workers 2
python -m "$study.report"
python -m unittest "$study.test_gapfork"
```

By default the commands verify existing files. To regenerate, add
`--write` to the generate and report commands. Generation checks the
original ledgers including warmup and both selection arms, then compares
all copied slots and prospective outcomes across both builds. The report
checks the complete exposed genotype census, energy total, drawn rank,
selected slot and matching retention variants before scoring families.
