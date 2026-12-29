# One bit across an interruption

29 December 2026 · [Plan](PLAN.md) · [Selected tables](../ternary/selected.json) ·
[Counts and paired comparisons](results.json) · [Roadmap D2](../../../../../../../ROADMAP.md#d2-learning-within-one-lifetime)

The full rule made the right choice on **all 46 first offers reached
after a pause**. Clearing one bit at the end of each pause cut that
count to 23. The two unreached offers remain in the scheduled
denominators below. Actual net energy exceeded all three registered
comparators in every paired copy. Both predictions passed.

The advantage over the one-step rule was concentrated immediately
after interruption. Across the 16-choice post-switch windows it was
only **5 to 8 extra successes per 128 scheduled**, below the ten
percentage point benchmark. A separate charge of one energy unit per
live tick against full alone would more than erase its energy margin.

## What did clearing the bit change?

| Pause duration | Full correct after pause | Reset correct | Both reached | Both missed | Improved / worse with full | Actual clearings |
|---|---:|---:|---:|---:|---:|---:|
| 4 ticks | 24 / 24 | 12 / 24 | 24 | 0 | 12 / 0 | 12 |
| 12 ticks | 22 / 24 | 11 / 24 | 22 | 2 | 11 / 0 | 11 |

At the **first** pause, before any earlier intervention, both
durations gave 8/8 for full and 4/8 for reset. The pre-choice energy,
health, site, all 16 features and original private vectors matched.
The difference arose from changing the supplied bit. Counting each
successive pause separately, the numbers of paired improvements were
4, 4, 4 and 4, 4, 3. No copy died during a pause. In the 12-tick
assay two full copies died before reaching the final pause and two
more died after it. All four deaths involved health loss.

## Phase scores

Each cell gives **first eight + last eight = total**, with denominators
64, 64 and 128. Unreached choices count as misses. The post-pause
column counts only the first offer after each pause across all three
phases. One-step and reset gave identical physical outcomes, as did
full and sham.

| Pause and arm | Initial | First switch | Second switch | Post-pause correct / reached / scheduled |
|---|---:|---:|---:|---:|
| 4, full or sham | 55 + 64 = 119 | 50 + 64 = 114 | 49 + 64 = 113 | 24 / 24 / 24 |
| Additive | 44 + 44 = 88 | 28 + 44 = 72 | 28 + 44 = 72 | 12 / 24 / 24 |
| One-step or reset | 55 + 58 = 113 | 50 + 58 = 108 | 49 + 56 = 105 | 12 / 24 / 24 |
| Scrambled | 27 + 23 = 50 | 21 + 12 = 33 | 8 + 13 = 21 | 9 / 16 / 24 |
| 12, full or sham | 57 + 64 = 121 | 51 + 64 = 115 | 47 + 40 = 87 | 22 / 22 / 24 |
| Additive | 44 + 44 = 88 | 28 + 44 = 72 | 27 + 27 = 54 | 11 / 22 / 24 |
| One-step or reset | 57 + 58 = 115 | 51 + 58 = 109 | 47 + 35 = 82 | 11 / 22 / 24 |
| Scrambled | 23 + 23 = 46 | 22 + 18 = 40 | 12 + 9 = 21 | 10 / 18 / 24 |

## Physical accounts

The horizon is 60 or 84 ticks per copy. The activity charge is one
unit per gather. Signed intake minus activity and upkeep gives the
recorded net change. The final column subtracts one unit per live
tick after the fact. It does not recompute survival or decisions.

| Pause and arm | Live ticks | Survivors / 8 | Intake | Activity | Upkeep | Net | After extra cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4, full or sham | 480 | 8 | +924 | 194 | 6 | +724 | +244 |
| Additive | 480 | 8 | +240 | 88 | 6 | +146 | −334 |
| One-step or reset | 480 | 8 | +804 | 198 | 6 | +600 | +120 |
| Scrambled | 342 | 2 | −216 | 172 | 5 | −393 | −735 |
| 12, full or sham | 622 | 4 | +864 | 184 | 10 | +670 | +48 |
| Additive | 622 | 4 | +210 | 81 | 10 | +119 | −503 |
| One-step or reset | 622 | 4 | +762 | 189 | 10 | +563 | −59 |
| Scrambled | 491 | 2 | −204 | 180 | 8 | −392 | −883 |

The full rule rested through all 96 and 264 observed zero-scent
ticks in the two families. Those ticks incurred zero and six upkeep
charges respectively. Compared with one-step, recorded net gains
were +124 and +107. Charging only full in the supplementary accounting
check yields −356 and −515 instead. The [evidence](results.json)
includes signed gaps against every arm. Counts in `by_copy` and
`by_body` give positive, tied and negative differences, respectively.

## What survives the pause?

The [independent search](../ternary/PLAN.md) selected these codes.
Each action row gives the choices at negative, zero and positive
scent, in that order. R means rest and G means gather.

| Rule | Action code | Update code | State zero | State one | Next bit after zero scent |
|---|---:|---:|---|---|---|
| Full | 12 | 1424 | R R G | G R R | Preserve |
| Additive | 4 | 1104 | R R G | R R R | Clear |
| One step | 12 | 1170 | R R G | G R R | Clear |

The one-step rule can use the latest cue and whether energy rose.
Its update ignores prior state. On nonzero scents the full and
one-step rules have identical actions at equal state and update
identically for every reachable outcome. At zero, both rest, so
energy cannot rise. Only full carries a one into the next tick.
Clearing full after each pause therefore predicts the same actions
and ledger as the one-step rule. This identity was checked at every
tick. The sham copy and restore also matched full.

The extra bit, access to the sign of energy change, the food schedule
and the two-action readout are supplied. The tables start at zero
in four known bodies from the [stock-8 reference](../../reference/README.md).
Unchanged native dynamics set upkeep, intake, activity costs, health
damage and death. The individual stays on its original site. Its
original private circuit still updates, with the motor outputs silenced.
The [disposable observer](readout.cpp) sets rest and gather weights
from the bit before evaluating the cue. At each state a constant and
scent weight suffice for the three choices. The two scores are
opposites and the five unused actions score zero. Every intended
action must win uniquely.

Each phase has eight signed offers, an uninterrupted run of zero
scents, then eight signed offers. The good sign switches twice.
Zero is visible and a gather at zero is always harmful. A pause
cannot directly reveal which sign pays. The two durations use
different packet orders, so a score difference between durations
cannot be attributed solely to elapsed time. Opposite starting
polarities give eight related copies per arm in each family. Reusing
these bodies provides no fresh population evidence. The test addresses
retention by an externally selected rule in an assisted environment.

## Reproduce

Run from the checkout root. Tests and the first reader command use
synthetic and public data. For full verification, use a fresh private
directory outside the checkout. The disposable builds verify archived
entries and prior states, compare all recording bytes and preserve
the native fixture checks. Scalar reconstruction verifies each choice,
intervention, charge, uptake, physical and private update. Only counts
and verification digests belong in the repository.

```sh
p=examples.research.duet.autopilot.lifetime.d2.interrupt
python3 -BS -m unittest "$p.test_interrupt"
python3 -BS -m "$p.run"
work=$(mktemp -d)
python3 -BS -m "$p.native" --work "$work"
python3 -BS -m "$p.run" --work "$work"
```
