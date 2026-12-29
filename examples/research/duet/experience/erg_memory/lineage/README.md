# When the same population wins four different ways

[Roadmap](../../../../../../ROADMAP.md#start-here) · [Starting point](START.md) ·
[Plan](PLAN.md) · [All measured pairs](comparisons.json) ·
[Proof and reproduction](certificates/README.md) · [Duration](TIME.md) ·
[Schedule checks](blocks/README.md)

Of 141 fixed simulated origins where copying won and fresh wiring
lost, **at least 78 kept that outcome under each of three separate
interventions**. The first prediction passed. The second, that more
origins consistently favored copying than consistently favored fresh
wiring, is unresolved by the full schedule totals alone.

The [disjoint blocks](blocks/README.md) subsequently resolved this
comparison to **2–72 more consistent copy wins** including the pilot.
The intervals below preserve the original analysis of unsplit totals.

## What was held fixed

On [the original schedule](../GROWTH.md), new memory rows begin
blank, copy eligible signs from an existing row or use fresh signs in
the same locations. For copying and fresh wiring we compared ordinary
operation with three separate changes.

1. Withdraw all marked input and incoming link placements once when
   the challenge begins.
2. Do that only on row three.
3. At births during the challenge allow parents to donate different
   strands for different rows.

Each comparison starts again at the corresponding original challenge
entry. These interventions are never stacked. Withdrawal cannot undo
development. Developmental deaths remain failures. Including ordinary
and exchange under blank growth, this gives ten binary outcomes per
origin. Repeated panels supply intersections and cross-checks, never
extra origins. The ten success counts are as follows.

| Growth | Ordinary | Broad withdrawal | Row three | Exchange |
|---|---:|---:|---:|---:|
| Copy | 164 | 139 | 159 | 164 |
| Fresh signs | 121 | 105 | 111 | 120 |
| Blank | 121 | — | — | 117 |

## What survives every change?

A consistent copy win requires survival under all four copy branches
and failure under all four fresh branches. A consistent fresh win
requires the reverse. The second row also excludes success under
either blank branch. Intervals use only 8,192 as the sample size,
the ten success counts and all 45 pair intersections.

| Comparison | Consistent copy wins | Consistent fresh wins | Copy minus fresh |
|---|---:|---:|---:|
| All origins | 78–121 | 37–86 | −8 to 84 |
| Neither blank branch survives | 52–110 | 20–86 | −21 to 81 |

The full lower bound is 55.3% of the 141 ordinary copy-only wins.
Fresh had 98 ordinary wins against copy. The signed difference was
bounded directly. In the second row, subtracting unrelated endpoints
would give a wider range. Each endpoint has a compatible integer
example and a proof excluding better values. Witnesses are alternative
allocations of anonymous counts. Their extremes may be incompatible
with each other. These are identification ranges, without a sampling
model or confidence level.

Across all ten branches 343–407 origins survived somewhere and
0–10 survived everywhere. Under copy, 12–19 survived exchange but
failed both withdrawals. Under fresh, 11–20 did so.

## Which interventions change the same outcomes?

Count a flip in either direction relative to ordinary operation within
the same growth rule. Two flips at one origin necessarily both remove
a success or both rescue a failure. Their intersection is exact because
the distance between the two treatments counts only exclusive flips.

| Growth and treatments | First flips | Second flips | Both | Both losses | Both rescues |
|---|---:|---:|---:|---:|---:|
| Copy, broad and row three | 35 | 17 | 9 | 4–9 | 0–5 |
| Fresh, broad and row three | 36 | 22 | 15 | 9–15 | 0–6 |
| Copy, broad and exchange | 35 | 26 | 11 | 6–11 | 0–5 |
| Fresh, broad and exchange | 36 | 19 | 7 | 0–7 | 0–7 |
| Copy, row three and exchange | 17 | 26 | 5 | 0–5 | 0–5 |
| Fresh, row three and exchange | 22 | 19 | 5 | 0–5 | 0–5 |

All six overlap predictions passed. A majority of row-three changes
also occurred with broad withdrawal. A minority of exchange changes
occurred with either withdrawal considered separately. This pattern
does not imply that withdrawing more wiring always hurts. With fresh
signs 11 survived broad withdrawal alone and 17 row three alone.

When we compare the **same intervention across the two growth rules**,
the result is weaker. With broad withdrawal, origins changing in the
same direction exceeded opposite changes by exactly one (1–10 same,
0–9 opposite). The strict positive prediction passed narrowly. With
row three the difference was zero (0–7 in each direction), so the
second prediction failed. Exchange was an existing reference, also
zero (0–9 each). Zero allows either no shared flips or perfect
cancellation.

## Verification and scope

The [integer checker](certificates/bounds.py) verifies both ends of
all 46 measures against each of 1,024 binary patterns. The
[comparison script](compare.py) also checks the 120 triples and
cross-checks signed results directly from pair tables. The last two
full panels supplied independent checks of the reconstructed arm
durations. These totals use all completed measurements for the ten
conditions at this schedule size. The earlier held job supplied none.

The experiment compares outcomes of altering growth and inheritance
in a selected digital environment. It does not show that the
controller learned during a lifetime. The separate [recurrent replay](../../../autopilot/lifetime/retention/parentage/README.md)
uses a different architecture and different evidence.
