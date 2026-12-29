# When the food switches, a fixed reset beats carrying a stale preference

29 December 2026 · [Frozen test](PLAN.md) · [Earlier experiment](../PLAN.md) ·
[New pools](pools.csv) · [Census](results.json) · [Edited lifetimes](utility.json)

**A simple forgetting rule evolved more often when the paying food
switched across a gap.** The rule rests on blanks and returns to a
fixed preference after any blank. On signed offers it gathers only
the preferred sign. A harmful harvest switches its preference.
The inherited rule specifies which sign to try after a blank.
It does not identify which sign now pays.

The earlier stable pilot count quoted in the frozen plan was off by
one. Exact reachable-state checks and a separate direct bit test give
**12 of 227**, with 60 of 63 in the reversal pilot. The new study
uses 512 different seeds. No pilot outcomes enter its comparison.

## New paired populations

Each of 512 founder pools started in both environments. Blank runs
last either two or four ticks. The hidden paying sign either stays
the same through a gap or reverses once. In both arms food can still
change spontaneously at 1/32 per signed offer after the first. Only
energy, births, deaths and space drive competition. We sampled one
uniformly drawn survivor per occupied population at 4,096 ticks.
The endpoint classification compares actions for every reachable
history, independent of the population's rank or endpoint energy.

| Arm | Assigned | Extinct | Occupied | Matching draw | Match absent from all founders |
|---|---:|---:|---:|---:|---:|
| Stable across gaps | 512 | 285 | 227 | 13 | 9 |
| Reversing across gaps | 512 | 459 | 53 | 50 | 19 |

Per assigned start the difference was **+7.23 percentage points**
(50/512 versus 13/512). There were 46 reversal-only wins, nine
stable-only wins, four matches in both and 453 in neither.
The paired exact two-sided sign probability was 4.34 × 10⁻⁷.
Both predictions held. There were 453 starts with no reset variant
among 256 founders. The last column counts successes among these
starts. It describes the appearance of an inherited policy, distinct
from what a cell acquires during one life.

The contrast among occupied samples alone, 50/53 versus 13/227,
conditions on survival. Many more reversing populations disappeared.
The experiment does not show that the reset caused all those
populations to survive. No fixed variant was inserted into a pool.

## One bit and an actual decision

Each of the 40 distinct matching tables appeared in one of four
behavioral variants. In every case, changing one inherited transition
bit made the table preserve its preference through blanks. All action
bits and all signed-offer updates remained fixed. Both a no-op copy and
restoration of the original bit reproduced each original event stream.

On the first new tape with a negative starting sign, table 124172
gathered a profitable positive cue and reached 80 energy. Four blank
ticks later, both copies had 76 energy and saw a positive cue.
The original had returned to a negative preference and rested,
spending one energy. The edited copy gathered. It lost ten energy in
the reversing world and gained six in the stable world. Swapping the
single state at this matched decision swapped the action.

Across all four variants, at the first return of food after a gap,
the reset was right in 255–256 of 511–512 opportunities in reversing
conditions. Retention was right in 48–51. In stable conditions the
reset was right in 255–256 and retention in 461–463. One life per
positive-start variant died before the first comparison. The benefit
comes from dropping an actively misleading preference. A rule that
understood the reversal could do better than roughly half.

## Utility over a lifetime

Each variant saw 256 new tapes and both starting signs, 512 lives in
each setting. Each tape scheduled 128 signed offers with ordinary
costs, stochastic changes and gaps. No births or mutation occurred.
Every distinct genotype matching one variant gave identical counts
for that variant. The variants reuse the tapes. Do not treat them
as independent replications.

The signs below are initial preference followed by reset preference.
The two death counts are original then edited. Energy changes are
the sum of final living energy for reset minus retention across 512
scheduled lives. Death earns zero living energy. The evidence also
keeps raw balances, including terminal costs.

| Variant | Stable / reversing samples | Stable deaths | Stable energy change | Reversing deaths | Reversing energy change |
|---|---:|---:|---:|---:|---:|
| ++ | 5 / 15 | 204 / 8 | −67,348 | 106 / 353 | +36,000 |
| +− | 2 / 8 | 185 / 8 | −66,528 | 96 / 353 | +37,186 |
| −+ | 3 / 10 | 193 / 8 | −67,066 | 107 / 358 | +35,717 |
| −− | 3 / 17 | 199 / 8 | −68,062 | 102 / 358 | +36,565 |

All variants met the utility predictions. Summing opposite starting
signs before comparing a tape, the advantage of reset grew in
255–256 of 256 tapes when changing the environment from stable to
reversing. After the first different action, survival and experienced
feedback can diverge. The following decisions are not matched-state
comparisons. The results apply to the supplied two-state digital
architecture. General learning and native W32 transfer remain open.

## Check the records

From the repository root with Python 3.10 or later and g++, use a
new private directory. The population driver checks two timings of
the unobserved flip, after the last food decision and at the final
blank. Both builds gave identical CSV records for 254,966,739 cell
decisions. A direct preference simulation independently checked
mortality, net energy and final living energy.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.change.reset
d=examples/research/duet/autopilot/lifetime/d2/colonies/change/reset
work=$(mktemp -d)
nice -n 5 python3 -BS -m "$m.generate" "$work/pools.csv"
cmp "$work/pools.csv" "$d/pools.csv"
python3 -BS -m "$m.census" > "$work/results.json"
cmp "$work/results.json" "$d/results.json"
nice -n 5 python3 -BS -m "$m.utility" > "$work/utility.json"
cmp "$work/utility.json" "$d/utility.json"
python3 -BS -m unittest "$m.test_reset"
```

Gap codes 2 and 3 indicate stable and reversing. The old imposed test
fields in the population CSV concern a different capability. Only the
independent policy census classifies reset. Event rows in utility.json
contain cue, paying sign (zero during a blank), pre-action balance,
private state, gather bit and energy change. Counts of wins, ties and
losses use this order. Missing counter entries have value zero.
