# A fixed preference for gathering reached the same survival ceiling

[Plan](PLAN.md) · [Paired counts](results.json) · [All worlds](worlds.csv) · [First harvest rows](../fixed/README.md)

A bonus for gathering at every decision kept every assigned world
alive to tick 2,048. The readout that kept the first harvest row
did the same. Favoring gather from birth produced 1,513,770 births,
128,055 more than keeping the harvest row. That is a 9.24% advantage
across the six panels. It won 235 matched birth comparisons and lost
149. The endpoint population totals were 133,464 and 109,232.

This simple alternative changes the interpretation of the apparent
benefit. The W32 ecology can support the entire observed survival
result without using private state to choose the action bonus. It
provides no evidence that remembering the first harvest is necessary
for survival, or that its additional machinery pays for itself.
The ceiling leaves open what would happen under longer observation
or a different ecology.

## Births by panel

Both treatments retained all 64 worlds in each row. The original
active control retained 16 of 384 assigned worlds across the six
panels. The fixed bonus produced more total births in every panel,
including 1,117,154 versus 1,028,184 across D4. Only the four
D4 rows had a predeclared birth comparison.

| Field | Visible spans | Fixed bonus | First harvest row | Fixed wins | Fixed losses |
|---|---|---:|---:|---:|---:|
| 17090929 | 1155 | 276,311 | 238,657 | 43 | 21 |
| 18090929 | 1155 | 281,881 | 265,736 | 38 | 26 |
| 17090929, D4 off | 1155 | 198,308 | 182,124 | 42 | 22 |
| 17090929 | 5511 | 271,807 | 243,006 | 39 | 25 |
| 18090929 | 5511 | 287,155 | 280,785 | 32 | 32 |
| 17090929, D4 off | 5511 | 198,308 | 175,407 | 41 | 23 |

With the fixed bonus, gather won 218,636,541 of 233,297,409
decisions (93.72%). With the harvest row, gather won 118,735,562
of 161,880,062 decisions (73.35%). The populations therefore faced
different numbers of opportunities despite the same number of
assigned world-ticks. Identical aggregate counts in the two D4-off
fixed runs reflect the same origins with no effect of polarity on
food and no cue dependence of this bonus.

## What this benchmark can test

The ordinary action policy can use current physiology and compete
with the preference. The intervention changes only the 384-point
bonus for the chosen row. Here the bonus goes to gather from birth
on every tick, including blank ticks. It never uses the cue, a prior
harvest or private state, and it does not force the winning action.
The table still updates but cannot affect this bonus. The inherited
policy, ecology and reproduction remain active.

All three arms used the same starting state in every assigned world,
verified by the initial state digest. The public
six-arm reference checks are the same as in the
[timing study](../gate/README.md). The new temporary CPU build had
to reproduce the active and harvest final states and exposure counts
from the [fixed-row study](../fixed/README.md) before the additional
policy ran in each panel. Its results are local diagnostics. No
modified run entered ERG or a reference population.

Each row in the ledger gives a world origin, policy, initial digest,
endpoint population, physical ticks and cumulative counts. Attempts
count decisions where gather won. Positive and spoiled count those
reaching stocked food. The paired comparisons use gather minus the
named policy. A tie in births means equal counts in that pair.
Births measure reproductive activity, not net growth. Populations
differ in occupancy, number of decisions and sometimes lifespan.
Repeated fields and rotations preclude treating these assignments
as independent replications.

## Reproduce

From the repository root, run

```sh
study=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.confidence.timing.native.gather
python3 -BS -m unittest "$study.test_gather"
python3 -BS -m "$study.experiment"
python3 -BS -m "$study.experiment" --replay --gcc14
```

The first commands audit the retained data offline. The last rebuilds
the ordinary and diagnostic serial kernels, checks all assigned controls
and reproduces the ledger with one CPU worker. It needs the matching
shared source and the same GCC 14.2 toolchain used in the fixed-row
replay. Omitting `--gcc14` selects the configured public compiler.
