# What did the other survivors compute?

At 72,000, in each of the eleven surviving S2400 populations, **at least
93% of living agents carry one or more of three signed comparisons of
energy balances**. Eight populations have a majority computing the
difference between the two older balances. Three have a majority
computing the change in successive differences. The same calculation can
arise from quite different wiring.

This is a **retrospective** description. We saw outcomes and some wiring
before defining these classes. The original [isolated triangle](../origin_link/RECURRENCE.md)
test and the [prospective repeat](../origin_link/VALIDATION.md) retain
their original definitions. The broader formulas below were exploratory
in **both** panels. No agents or worlds were rerun, evolved, selected
for breeding or edited in this analysis.

## What a carrier has

A, B and C are the most recent, second most recent and third most recent
recorded energy balances, in that order. The circuit updates **after**
a tick. Its stored signs contribute to the next decision. Positive means
a push toward rest relative to gathering. The actual choice also depends
on the other memory terms, native scores and the other five actions.
Balances include costs and reproduction fees. A drop in balance alone
does not identify spoiled food.

| Column | Oriented expression | When the unit favors rest |
|---|---|---|
| older | C−B | The older step lost energy |
| curve | A−2B+C | The latest change exceeded the preceding change |
| gap | C−A | Energy declined over the two steps combined |
| rise | A−B | Energy increased on the most recent step |

The first three form the union in the tables. The last is a frequent
companion. Each exact match requires the listed coefficients after
orienting by the sign of the unit's expressed rest-minus-gather weight.
Repeated copies count once per agent. A carrier can have several matches
and can be too young to have used the comparison yet. An output with
zero weight difference cannot qualify.

### All four original S2400 survivors

The left census in each cell is at entry to the harsher period, tick
57,600. The right is the intact population at 72,000. Each is a fresh
census, so the two sides refer to different individuals.

| Seed | Alive | Isolated triangle | Older | Curve | Gap | Curve and gap | Rise | Three-way union |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4130827752 | 512 → 508 | 217 → 488 | 227 → 488 | 0 → 0 | 1 → 0 | 0 → 0 | 4 → 0 | 228 → 488 |
| 4131529711 | 512 → 385 | 113 → 368 | 113 → 368 | 0 → 0 | 5 → 0 | 0 → 0 | 2 → 63 | 118 → 368 |
| 4131676389 | 512 → 512 | 0 → 0 | 75 → 2 | 200 → 485 | 139 → 375 | 48 → 374 | 329 → 470 | 362 → 486 |
| 4132619319 | 512 → 512 | 0 → 0 | 305 → 491 | 0 → 28 | 31 → 0 | 0 → 0 | 325 → 506 | 336 → 493 |

The absolute weights below are sums over **units** including duplicates,
before multiplication by 96 and the sign of the hidden value. They
describe a potential vote. Many units are silent on a given tick.

| Seed | Older weight | Curve weight | Gap weight | Rise weight |
|---|---:|---:|---:|---:|
| 4130827752 | 797 → 3146 | 0 → 0 | 2 → 0 | 9 → 0 |
| 4131529711 | 585 → 3223 | 0 → 0 | 24 → 0 | 3 → 181 |
| 4131676389 | 256 → 3 | 677 → 3854 | 583 → 2434 | 1468 → 1650 |
| 4132619319 | 1655 → 4787 | 0 → 58 | 116 → 0 | 954 → 3456 |

### How the four circuits differ

* **4130827752 and 4131529711** retain an old balance and subtract a
  newer one. In the first, the common three hidden values are −A, B,
  C−B. In the second they are −A, −B, B−C with negative output weight
  on the last term. The signs cancel in the motor readout. The first
  has 490 matching terminal units in 488 agents.
* **4132619319** computes the latest change first and saves it one more
  tick. Its common circuit gives A, A−B, B−C, with negative rest contrast
  on the last term. It needs no direct connection from the first unit
  to the last. All 491 terminal older carriers also have a rise output.
  Among the 480 with three real readings, the older weight exceeds the
  rise weight in 384, ties in 59 and is smaller in 37. When C differs
  from B, these two votes together follow the older sign in 113 of 114
  cases and tie once. Two agents have an extra older unit.
* **4131676389** also computes the latest change. Its recurring first
  three values are −A, 0, A−B. One output combines that change from the
  previous tick with B−A to make −A+2B−C, then uses a negative rest
  contrast. Another subtracts the old change from B−A to make C−A.
  At the end 374 agents carry both and 364 of those also carry rise.
  Only one carries all three older, curve and gap.

### Why adding the two expressions gives the wrong motor prediction

Let d = C−B and r = A−B. Curve and gap are d+r and d−r. Their
arithmetic sum is 2d. The engine instead adds their **separately
signed, weighted** votes. The signs agree when |d| exceeds |r| and
oppose each other when |r| exceeds |d|. Equal magnitudes leave one
or both votes at zero.

At the end of 4131676389, 372 joint carriers have three real readings.
Of those, 232 have both votes zero, 63 have matching nonzero signs,
10 have one zero and 67 have opposing signs. The weighted pair differs
from the sign of d in 57 cases. In 55 of them d is zero. When d is
nonzero the pair agrees in 76/78 cases.

For a concrete disagreement, terminal agent 210039 has A = 60, B = 55,
C = 56. The older difference is positive. Curve gives +768 and gap
gives −960, for a combined −192. Rise adds +384, taking the full memory
contrast to +192. These are stored-state score contributions, with no
claim about the next executed action.

## Seven survivors from the repeat

| Seed | Alive | Older | Curve | Gap | Three-way union |
|---|---:|---:|---:|---:|---:|
| 4270126529 | 512 → 511 | 16 → 20 | 424 → 495 | 10 → 6 | 434 → 504 |
| 4270158157 | 512 → 495 | 16 → 60 | 461 → 485 | 0 → 0 | 462 → 485 |
| 4270474437 | 512 → 403 | 408 → 391 | 0 → 0 | 10 → 0 | 418 → 391 |
| 4270909322 | 512 → 452 | 419 → 421 | 3 → 0 | 0 → 0 | 422 → 421 |
| 4271067462 | 512 → 512 | 121 → 490 | 55 → 3 | 18 → 68 | 184 → 495 |
| 4271431184 | 512 → 442 | 294 → 431 | 0 → 0 | 0 → 4 | 294 → 432 |
| 4272000488 | 512 → 477 | 172 → 452 | 0 → 0 | 134 → 0 | 296 → 452 |

The two curve-majority repeats show how little the gap vote is needed
for the curve to be common. In 4270909322 all 421 terminal older carriers
have a zero-valued first unit wired into later ones. That breaks the
isolation test even though the next three values are A, B and C−B.

### Failed entrants matter

Among the 256 original S2400 starts, 46 entered the challenge and four
survived. In the 256 repeats, 64 entered and seven survived. At least
one exact union carrier was present in 14 and 25 entrants respectively.
Ten and eighteen of these populations still died out. Even a single
older carrier occurred in all eleven eventual survivors and in 22
failures. Rarity and prevalence give very different evidence.

Rank all entrants by their union fraction at 57,600. The original
survivors rank 1, 2, 3 and 5. Seed 4130953476 had 139/512 carriers
and failed, while 4131529711 survived with 118/512. The repeat survivors
rank 1 through 7 with the smallest at 184/512 and largest failure
at 120/509. **Structural depth alone already ranks the same seven
first** in the repeat and ranks the original survivors 1, 2, 4 and 5.
The data give little reason to prefer the three formulas as a predictor
over simply counting deep agents. A test of added predictive value
would need new origins, a fixed scoring rule and a depth comparison.
A causal claim about these outputs requires manipulating them.

## Reconstructing and checking the calculation

Each expressed input and each active edge takes the sign of the sum
of the homologs. Only edges from lower indices are active. For unit i,
start with its input coefficient, then add each incoming unit's vector
shifted one lag and multiplied by the edge sign. This gives the raw
linear expression in A through F. Maximal width six and strict ordering
guarantee that six readings suffice. Missing pre-birth history is zero.
An independent pass evaluates the simultaneous clipped updates from
oldest to newest and compares every hidden value to the snapshot. It
also checks the native tick, population, ID mapping, age and latest
balance, with 30 for a newborn.

For balances in [0,M], take the larger of the sum of positive
coefficients and the absolute sum of negative coefficients. Multiplying
that number by M bounds the absolute linear value. Take the **maximum
of these factors across the unit and all ancestors**, even on paths
whose contributions cancel. If the result times M is at most 1023,
induction proves every relevant update is linear. Bounding only the
strict ancestors certifies the sign, because clipping the last value
alone preserves sign. For example, an internal A+B can saturate even
if the final algebra is C−B. The tests include an example where that
saturation reverses the final sign.

Both censuses of the 43 original histories across all arms and 52
repeat histories with structural depth ≥3 at either endpoint give
53,846 agent observations and 143,576 checked hidden values. All
clipped replays match. The bound using each agent's largest stored
balance certifies 143,543 values. Eight linear predictions differ
from clipped values, five on units with nonzero rest contrast. No sign
changes. All 10,233 exact union outputs pass the bound on their recorded
histories. This check covers the snapshots only.

Two sensitivity checks help separate function from wiring.

* Allow any oriented expression using A through C, with positive
  coefficient on C and coefficients summing to zero. This removes
  dependence on a common energy offset in the linear range. It changes
  the third original survivor's 362 → 486 to 370 → 488. The other
  three original union counts are unchanged.
* Group all positive multiples and opposite multiples of each target
  vector by agent. Keep a family if the aligned absolute weights exceed
  the opposing ones and **all** its units have a certified sign over
  [0,1023]. At least 93% of agents in each surviving population still
  have one such family at 72,000. Other noncollinear outputs and native
  scores can override that vote.

## Reproduce from archived observations

Use Python's standard library from the repository root. Set
`ROOT` to the extracted archive directory containing `origin_link` and
`filters`. The verifier rebuilds all eight tables in a temporary directory
and compares every byte. For first generation in an empty destination
omit `--verify`.

```bash
e=examples/research/duet/experience
python3 -B "$e/filters/test_filters.py"
python3 -B "$e/filters/analyze.py" "$ROOT/filters" --verify
```

The analysis reads the original `cohort/res/censuses.csv`, replay rows
and states under `cohort/cases`, and the repeat `validation/panel.csv`
and `validation/snapshots`. The [cohort](../origin_link/cohort.py) and
[repeat](../origin_link/validation.py) checks establish replay provenance.
A population lacking any motor path from C or earlier at both endpoints
cannot carry an output that depends on C. Only those structurally
impossible zeros are inferred for unsampled challenge entrants.

| Table under `filters/res` | Contents |
|---|---|
| `census.csv` | Both endpoints of selected histories, including extinction. Triangle uses isolated triples. Proportional includes positive multiples of older. Full older requires the inclusive bound on [0,1023]. |
| `entrants.csv` | All original and repeat S2400 entrants in descending order of the exact union fraction within each panel. Reverse counts the opposite orientations. |
| `vectors.csv` | Oriented exact vectors, primitive forms, unique agents, output counts, weights, sign activity and clip checks. Zero denotes the zero expression. |
| `wiring.csv` | Each exact pattern's upstream wiring. Column hᵢ gives the input sign then the incoming signs from indices 0 through i−1. Empty cells lie outside that graph. |
| `overlap.csv` | Agent counts by four presence flags in table order. |
| `pairs.csv` | Joint curve and gap carriers aged at least three, with the vote comparison above. |
| `agents.csv` | Both censuses of surviving S2400 histories. Real readings padded with zeros, duplicate counts, weights, opposing weights and actual score contributions. |
| `units.csv` | Nonzero rest-minus-gather contrasts in those same agents. Signed gain, raw and oriented coefficients, ancestor and inclusive bounds, safe maximum balance, actual and linear values. A blank safe maximum means a zero bound. |
