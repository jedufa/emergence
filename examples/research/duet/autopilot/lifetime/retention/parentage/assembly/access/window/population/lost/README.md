# Controller combinations returned in every population that later died

[Plan](PLAN.md) · [Aggregate evidence](results.json) ·
[Original transmission panel](../../../../../../../transmission/README.md) ·
[Selected survivor](../README.md)

All **15 of 15** populations that reached the challenge and then
went extinct lost and later recovered a controller pair absent at
entry. **Twelve of 15** also recovered a motor response absent at
entry. Three had returns of new pairs alone. Every population
produced new types under both definitions. Both predictions passed.

The [historical fixtures](../../../../../../../durable/PLAN.md)
include one other loss before entry and one survivor through the
full challenge. Neither counts among these 15. The result shows
that reassembly can occur even as a population approaches extinction.
It does not establish a survival benefit. Exposure differed markedly.
The 15 challenges lasted 680–1,216 ticks each, against 14,400 in
the selected survivor.

## What came back?

A type returned after at least one completed boundary with no living
carrier. A replacement on the same boundary left no gap. A type is
new if absent at entry in that world. Count each type separately in
each world. Several carriers returning together count as one event.

| Type and status at entry | Worlds with a return | Types | Types returning | Events | Gaps ≥56 | Gaps ≥305 | Longest gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exact pair, absent | 15 | 1,057 | 96 | 100 | 32 | 0 | 249 |
| Motor response, absent | 12 | 268 | 31 | 34 | 13 | 0 | 173 |
| Exact pair, present | 15 | 4,027 | 125 | 133 | 67 | 4 | 457 |
| Motor response, present | 13 | 1,383 | 42 | 47 | 26 | 1 | 320 |

The gap columns count events. Fourteen worlds had a new pair return
after at least 56 empty boundaries and nine had a new response return
after such a gap. The only absences of 305 or more before a return
were for types already present at entry.

The pair consists of the two inherited sequence strings in either
order. A response groups pairs by the 96 score differences from rest
on the original 16 four-reading histories with zero starting state.
Different pairs can have the same response. Neither measure establishes
a learned rule, a winning action or an individual's memory duration.

## Verification

The two original CPU builds reproduced the archived frames, counters,
parent records, donor copies and motor probes. They agreed byte for
byte on the frozen birth and exit records. The observed 13,359
boundaries include the 15 entry censuses and every tick through
extinction. All 7,680 entrants and 5,092 births have recorded deaths.
Each last living cohort matches the archive. Counting occupancy
changes at each boundary and merging individual lifetimes independently
gave the same intervals for both classifications.

Run from the repository root. Tests use synthetic histories and public
aggregates. The remaining commands replay the original assignments
without changing any trajectories, writing private observations only
in a new owner-only directory outside the checkout.

```sh
p=examples.research.duet.autopilot.lifetime.retention.parentage.assembly.access.window.population.lost
python3 -BS -m unittest "$p.test_lost"
work=$(mktemp -d)
python3 -BS -m "$p.native" --work "$work"
python3 -BS -m "$p.run" --work "$work"
```

Keep the directory private for [the timing comparison](../local/OFFSETS.md).
The two builds are consistency checks on the same 15 histories.
