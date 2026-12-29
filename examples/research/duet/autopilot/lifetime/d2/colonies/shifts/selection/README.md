# Does one newly evolved mutation produce more offspring?

[Roadmap D2](../../../../../../../../../ROADMAP.md#d2-learning-within-one-lifetime) ·
[Plan](PLAN.md) · [Confirmation](../confirmation/PLAN.md) ·
[Live census](../wild/PLAN.md)

**The first exact mutation bought about 16% more direct offspring**
than an unchanged table from its parent in matched short continuations.
When only the focal individual's rule became unpredictable, a smaller
advantage remained. Actual sibling histories alone showed no detectable
difference. These are local effects at the first opportunity for this
mutation in each population. They do not measure fixation or adaptation
beyond this ecology.

## What changes in the experiment

At the first birth carrying the exact four-state switch, save the
**whole colony** after placement. Each continuation starts with two
copies of that colony. Only one newborn's table differs. One keeps
the observed one-bit mutation. In the other, that newborn receives
its parent's table. The parent stays as it was in both. Birth order
is fixed before learning whether that child will survive or reproduce.
If it is already displaced, both sides receive zero offspring.

The exact switch predicts the paying sign and whether the sign will
reverse at the next blank. It updates both predictions after a
harmful harvest. A gap without food can change the paying sign, and
the governing rule itself can change invisibly at the same time.
Each cell has its own hidden sign and rule. Sharing a slot across
alternatives enables the same encounters until the first removal.

Count all **direct births through 128 more ticks**. Children may
themselves mutate, die or reproduce. A proposed child counts even if
displaced before acting. Also count the entire family still occupying
slots at 128, including the focal cell if alive. Each colony faces the
same occupancy limit, energy costs and chances of point mutation and
replacement as in the original experiment. Additional births can
displace the parent, alter later competition or leave no family at all.

Each matched pair shares random draws by tick and slot. The newborn
starts at energy 64 and state zero, with each of four possible private
sign and rule combinations on eight tapes. Every other cell keeps its
actual state. Repeat with just the focal individual's hidden rule
changing independently at each gap. Neighbors and offspring retain
the original slow rate. These continuations are new simulated futures.
The [capture](capture.cpp) separately preserves each observed history.

## Results

All 3,072 archived census lines matched byte for byte, including
histograms, cumulative counters and sampled ranks. Of 1,024 assigned
populations, 115 went extinct and 289 produced an exact switch at
least once. No extinct population produced one. Four of the first
entrants were displaced on the birth tick. All 285 remaining entrants
faced a full population of 256 with no other exact switch present.
No prior entrant was needed. No final survivor was required.

The 289 assignments with an entrant contribute equally. Each rate
has 9,248 paired continuations. The probability of any birth and the
number of living family members include all losses.

| Endpoint at 128 ticks | Exact | Parental copy | Mean difference and 95% interval |
|---|---:|---:|---:|
| Direct births, slow | 1.0722 | 0.9255 | +0.1467 [0.1322, 0.1611] |
| Direct births, unpredictable | 0.4603 | 0.4350 | +0.0253 [0.0161, 0.0345] |
| Any birth, slow | 54.50% | 49.55% | +4.95 points [4.37, 5.55] |
| Living family, slow | 1.1379 | 0.9295 | +0.2084 [0.1819, 0.2344] |
| Living family, unpredictable | 0.5705 | 0.5142 | +0.0563 [0.0389, 0.0740] |

The paired difference between direct birth effects was **+0.1214**
[0.1066, 0.1367]. A single-bit gain may also reflect changes
in immediate choices. The residual effect leaves room for benefits
beyond tracking. Among the 40 parents already meeting the
fixed-rule criterion, the direct birth advantage was smaller at
+0.0430 [0.0289, 0.0594] under slow changes and +0.0125
[−0.0125, 0.0406] under unpredictable changes. For the other 249
parents the estimates were +0.1634 and +0.0274.

Slow direct birth differences favored the mutation in 245 pools,
tied in 36 and favored its parent in eight. At the individual tape
and start level, 8,026 of 9,248 pairs tied. Restricting to each
newborn's actual sign and rule gives +0.1484 [0.1207, 0.1773].
Assigning zero contribution to the 735 pools without a first entry
and averaging over all assignments gives +0.0414
[0.0358, 0.0472]. This last number combines opportunity and effect.
It does not estimate an intervention in those 735 pools.

Only 142 of the 289 first entrants had an earlier unchanged sibling
from the same parent. All 142 had fully scheduled observation windows.
Each group produced 140 actual offspring in total, a difference of
0.000 [−0.282, 0.268] per pair. Entrants produced more in 55 pairs,
less in 49 and the same in 38. The interval includes the paired
continuation estimate. Earlier siblings had different birth times,
experiences and competition. Their availability also depends on the
parent having reproduced previously.

## Reproduction and evidence

From the repository root with Python 3.10+ and g++ supporting C++17,
use a new temporary directory outside the checkout. The following
commands run the tests and independently regenerate and compare every
saved file. The optional `--write` replaces this folder's three evidence
files. The two-worker CPU run uses no remote services.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.selection
work=$(mktemp -d)
python3 -BS -m unittest "$m.test_selection"
python3 -BS -m "$m.run" "$work" --jobs 2
```

[Origins](origins.tsv) records all assignments. IDs 1–256 are founders
and subsequent IDs follow birth proposal order. Zero IDs denote absence.
A slot of −1 indicates no placed entrant. End is zero if still alive at
cutoff. Reasons 1 and 2 mean energy death and displacement. Birth counts
refer to the first 128 turns or until removal. A prior sibling is the
nearest earlier child receiving an unchanged copy from the same parent.

[Outcomes](outcomes.tsv) contains each pool's totals by rate and start
set. The observed starts are a subset of the balanced panel. Rates
are out of 16. Wins and losses refer to direct birth counts.
[Results](results.json) reports equal-pool averages and pointwise
95% percentile intervals from 8,192 paired resamples of whole pools.
The same indices are used across alternatives and rates. These intervals
account for variation across sampled origins including their finite
continuations. They do not treat repeated tapes as independent
evolutionary origins or adjust across secondary endpoints.

The continuation seeds are 9811000000000 plus 16 times the pool ID
plus tape index 0 through 7. A separate rejection reserve uses
9812000000000 as its base. Each newborn's placement and private
initialization use the slot of the parent that produced it. Every
pair checks the complete sequence of cues, hidden signs and modes up
to first removal. This is a check on matching. No actor observes the
hidden sign or mode. An [independent Python calculation](audit.py)
replays both alternatives under both rates for the first placed
entrant in batch order on tape zero from its actual start. The
tests independently check every pool's entry status against the
[live census](../wild/counts.csv).
