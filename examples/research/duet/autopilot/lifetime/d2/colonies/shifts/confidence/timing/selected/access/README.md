# How far can one ordinary mutation take this controller?

**One bit closes most of the gap. None closes it completely.** In After,
the rule can change only after a pause. The simple four-state rule that
drops its strength after a blank outperformed the evolved table from
pool 13000136. Among all 160 legal single-bit neighbors, bit 90 gave
the largest expected income and survival in both tested ecologies.
It preserved both earlier controlled responses.

[Registration](PLAN.md) · [Every proposal](neighbors.csv) · [Controls](controls.csv)
· [Counts and ties](summary.json)

| Ecology | Controller | Mean net energy | Alive at offer 192 |
| --- | --- | ---: | ---: |
| After | Evolved draw | 188.108 | 87.608% |
| After | Bit 90 | 238.681 | 92.885% |
| After | Best simple rule, reset on blank | 241.144 | 93.254% |
| Between | Evolved draw | 165.328 | 85.619% |
| Between | Bit 90 | 191.176 | 89.284% |
| Between | Best simple rule, retain on blank | 217.378 | 91.887% |

Bit 90 closes 95.4% of the After income gap and 93.5% of the survival
gap. The remaining differences are 2.463 energy and 0.368 percentage
points of survival. No legal point mutation of this table matched
the best of the [16 simple rules](../../utility/PLAN.md) on either
measure in either ecology. The strongest comparator here was also
the stronger of the two previously tested four-state rules in each
environment.

## How many changes helped?

| Outcome versus the original | Between | After |
| --- | ---: | ---: |
| Higher survival | 13 | 12 |
| Higher net energy | 10 | 9 |
| Higher on both | 10 | 9 |
| Higher on both with both response splits intact | 4 | 4 |
| Tied on both | 90 | 90 |

Eight proposals improved both outcomes in both ecologies. Three of
these, bits 90, 92 and 103, kept both fixed contrasts. Each column
covers 160 legal neighbors of one genome. The eight rejected masks
remain in the ledger with no scores. For ties and comparisons use
the tolerances in the plan. Tied scores need not mean identical behavior.

## What bit 90 actually changes

Bit 90 changes the destination of a B loss in private row 3 from
row 4, which prefers A, to row 5, which prefers B. A recent gain
on B can now protect that preference against one loss. The earlier
[A placement and order tests](../../order/README.md) still pass with
the same histories, food and all five lengths. Those two tests do
not cover every relevant path through the controller.

A separate **post-census check** illustrates the B decision. Start
in row zero and let the cell gather A and lose, then gather B twice
and gain both times. Place the same pause between the B gains or
just before a B loss. All gathers are voluntary. In both paths the
cell prefers B before the loss and retains B on a gain control.

| After a B loss | Next B payment in After | Original | Bit 90 |
| --- | ---: | --- | --- |
| Pause between gains | 0.74750 | Switch to A | Keep B |
| Pause immediately before loss | 0.44884 | Switch to A | Switch to A |

The calculation includes the initial A loss as evidence for B. These
are observer probabilities at the next immediate opportunity. The
cell receives no confidence input. This example tests a response
created in a copy. The census does not show that the mutation occurred,
spread, or improved family persistence. Many other histories can also
reach the altered transition.

## Reproduce

From this directory use Python 3.10 or later and a C++17 g++ compiler.

```sh
python3 -BS test_access.py
python3 -BS census.py
```

The [driver](census.py) reads the tagged original table, verifies every
proposed bit against the [previous edit ledger](../../order/edits.csv),
and uses its labels for preservation of the two fixed responses. It
compiles the same 16 competitor policies used in the utility comparison.
The all-signed competitor may gather both foods while declining blanks.
Its mask is allowed only as a comparator here. No rejected mutation
enters the calculation.

The independent [probability solver](life.cpp) propagates the joint
distribution of hidden sign, private row and energy. It branches on
both cues, errors and pauses, updating state even on a refusal.
It charges a failed gather on a blank and stops at the lethal tick
even within a longer pause. Net income includes lethal overshoot.
Mean ticks and attempted blank gathers include all starts. The
calculation checks conservation of energy and probability at every
signed offer. Scores are computed expectations under the stated law,
with floating-point rounding.

The [tests](test_access.py) compare 1,086 short-life calculations with
integer probability sums, including unselective and blank-gathering
tables. The full census checks all 36 values in the 12 endpoint rows
of the [earlier calculation](../isolated.csv). By default the command
verifies the three evidence files byte for byte. Add `--write` to replace
them. No population is evolved or changed by this experiment.

The separate [population experiment](competition/README.md) tests
the strongest change in competition with an untouched neighborhood.

[Historical replay](natural/README.md) found the same behavior on
other backgrounds. The [parent comparison](origin/README.md)
explains why this did not guarantee an advantage at either birth.
