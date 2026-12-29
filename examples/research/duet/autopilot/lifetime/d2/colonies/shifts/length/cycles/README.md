# It mattered which pauses were long

29 December 2026 · [Plan](PLAN.md) · [First 512](results.json) · [Fresh 512](repeat.json) · [Changed environment](../coverage/README.md)

During evolution, every pause lasted either one, two, four or five
ticks. Each of the original unfamiliar lengths, three, six and nine,
was divisible by three. We noticed this after the first aggregate
result. We wrote the [tests](PLAN.md) before classifying individual
cycles and examining the fresh cohort.

## An internal rhythm

Start in a state reachable just after an offer. Apply the blank
transition repeatedly. Some machines prefer one scent after one,
two, four or five consecutive blanks, and the opposite scent after
three, six or nine. Count a draw if any such starting state exists.
This is a property of the table. We do not know how often each
starting state occurred during a life.

The pattern appeared in 196 of 447 active draws against 55 masked
in the first cohort. In the new cohort it appeared in 201 of 457
against 63. A cycle of three transitions by itself is insufficient.
For instance 207 active draws in the second cohort had a reachable
cycle of length three. Six lacked this decision pattern.

## What if the total wait stays the same?

Compare the difference between active and masked branches, using
the same signed offers and the same elapsed time within each triplet.

- At mean duration three, active draws in the replication lost
  69,675 correct returns on repeated threes. They gained 60,684
  on permutations of 1, 4, 4 and 50,008 on 2, 2, 5.
- At mean duration six, they lost 68,023 correct returns on 3, 6, 9.
  They gained 74,413 on 4, 7, 7 and 56,967 on 2, 5, 11.

Both predicted differences passed in the replication. At mean three,
259 paired margins improved and 108 declined. At mean six the counts
were 293 and 115. Both two-sided paired sign probabilities were below
0.000001. The first 512 showed the same directions. The first return
of the entire life, before evidence of the rule, showed no reliable
contrast. These tests use signed differences, with twice the mean
difference stored to avoid rounding. There were 55 additional absent
ties in the replication and 65 in the original. The tests omit them
from the non-tied sign count.

## Is the pattern relevant to behavior?

In the replication, the 201 active draws with that property lost
108,997 correct returns relative to their masked partners on 3, 6, 9.
The other 256 active draws gained 40,974. Membership depends on
evolutionary outcomes, so this split is descriptive. Holding private
state constant after the first blank in each gap recovered 193,894
correct returns on active draws and 54,377 on masked draws. The costs
of the extra blank decisions remained. This intervention also changes
other possible uses of blank updates. Simply switching off access to
the third bit after evolution cost the active draws 19,824 correct
returns overall, with 147 improvements and 166 losses. A deactivated
table does not recreate a population that always lacked access.

The [population experiment](../coverage/README.md) then included
the missing length during evolution. Its narrower gain on a wider
mix of unfamiliar lengths is a reason to vary which durations count
as unfamiliar.

## Reproduce

The [first rows](counts.csv) and [replication rows](repeat.csv) use
indices zero through five for the triplets in plan order, six for
holding the first blank state, and seven for changing the bit mask.
The last two use durations 3, 6, 9.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.length
d=examples/research/duet/autopilot/lifetime/d2/colonies/shifts/length
python3 -BS -m "$m.cycles.study" "$d/ledger" --save first.csv | cmp - "$d/cycles/results.json"
python3 -BS -m "$m.cycles.study" "$d/repeat/ledger" --repeat --save second.csv | cmp - "$d/cycles/repeat.json"
cmp first.csv "$d/cycles/counts.csv"
cmp second.csv "$d/cycles/repeat.csv"
```
