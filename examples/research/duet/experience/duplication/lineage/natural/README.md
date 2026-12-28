# Did the naturally occurring B−C agents use the comparison?

**Yes. The third row changed real choices in 27 of 35 agents.** The
calculation arose in the unedited population. All 27 had a positive
sum of immediate gather/rest differences once at least three readings
were available. The last agent expressing B−C died on challenge step
856 of 14,400.

| Cohort | Used the vote | Mature decisions | Changed winners | Net gather/rest energy |
|---|---:|---:|---:|---:|
| At fork | 9/14 | 1,140 | 103 | +394 |
| Born in challenge | 18/21 | 4,605 | 390 | +1,812 |
| Total | 27/35 | 5,745 | 493 | +2,206 |

Among the 493 changed winners, the factual action was gather instead
of rest 425 times and rest instead of gather 62 times. The remaining
six switches involved other actions. The 487 gather/rest comparisons
gave 448 immediate gains, 31 losses and eight ties. The 63 decisions
before three readings included six more switches, all at age two.
Those are excluded above because C was still missing.

**Evidence for discrimination.** Across the 5,745 mature decisions,
replacing C by B gave exactly the same winners as silencing the direct
vote. The observed B−C values never clipped. Positive B−C changed 428
choices and negative B−C changed 65, with 17 agents showing both.
Among 1,058 eligible paired probes, 724 gathered only after a positive
earlier harvest, none only after a negative one, 77 in both cases and
257 in neither. These are repeated measurements on related agents.
The +2,206 is a sum of private one-step differences on the factual
trajectory. No alternate population received that amount of energy.

## What happened to the calculation?

Twelve B−C agents became parents in 31 distinct births. Of those
children, 19 expressed B−C, ten had fewer than three rows and two had
a different third row. Six births had two B−C parents, so summing
parent counts would double-count six children.

The other **two B−C births had parents who did not express it**.
All six births capable of producing this combination from such
parents came from the same pair, 169683 and 169698. Their six
offspring had identical seven-component third-row motor weights.
Within the measured strand profiles only the first sensor at locus 0
varied. Pairing +1 with −1 cancelled that sensor and left a zero
third row in four siblings. Pairing +1 with −2 enabled B−C in two.
Agent 169982 changed none of nine mature choices. Its sibling 170016
changed nine of 90, for +38 immediate energy. These siblings can
differ elsewhere in their genomes, lives and surroundings.

The later [opportunity check](access.py) distinguishes realized
matings from genetic possibility. The last actual parent pair able to
produce B−C did so on step 511. The last changed winner occurred on
step 836. Agent 170287 made the last decision on step 856.

| After step | Living | Expressing B−C | Compatible strand combinations across distinct agents |
|---|---:|---:|---:|
| Fork | 512 | 14 | 12,418 |
| 511 | 169 | 11 | 1,018 |
| 855 | 132 | 1 | 58 |
| 856 | 129 | 0 | 0 |
| 14,400 | 480 | 0 | 0 |

The 58 combinations ignore distance and mating eligibility. The
last two copies of one relevant profile were both in 170287. Once
it died, even allowing **arbitrary copies of surviving strands**
could no longer assemble this third-row polynomial. Mutation was off
and offspring inherited whole strands. This conclusion is specific to
B−C in row 2. Other computations can still use those same readings.

## How comparable were other controllers?

The table counts decisions changed by silencing the third row with ≥3
readings in the same early challenge windows.

| Steps | B−C | −A+2B−C | Other third rows |
|---|---:|---:|---:|
| 1–64 | 41/605 | 1,601/10,825 | 1,086/8,542 |
| 65–256 | 126/1,204 | 5,307/29,563 | 2,008/15,684 |
| 257–512 | 170/1,911 | 6,259/34,904 | 1,216/7,337 |
| 513–1,024 | 156/2,025 | 12,097/63,204 | 915/3,251 |

The groups have different output weights, ages and histories. Matching
on the same tick, cohort and seven third-row motor weights left **just
six decisions per side** for B−C against −A+2B−C. Against other third
rows there were 21 changed winners in 270 B−C decisions and 39 in 310
comparison decisions. In those matched groups, 32/46 B−C paired
probes and 0/50 other paired probes gathered only after positive
harvest. The small overlap and unequal contexts preclude ranking
fitness or attributing the disappearance to the formula itself.

## An actual decision

On challenge step 4, agent 169495 had readings A=65, B=60, C=55.
The third row read +5. Only the sign enters the motor vote. With
the other contributions held fixed, the row lowered rest by 192 and
raised gather by 192.

| Private comparison at that decision | Rest score | Gather score | Winner |
|---|---:|---:|---|
| Third row's direct vote silenced | 702 | 551 | Rest |
| Actual direct vote | 510 | 743 | Gather |
| Earlier harvest sign reversed | 894 | 359 | Rest |

Two steps earlier the agent had gained six units from food and paid
one for gathering, moving from 55 to 60. In the paired test C=67
would yield the same B=60 after a six-unit loss and the same cost.
At step 4 the actual gather brought six units, worth five after cost.
The [score record](data/contexts.csv) keeps all seven alternatives.

## What was measured

This [retrospective observation](PROTOCOL.md) follows all 512 living
agents at the 57,600 fork and all 39,812 births on the original intact
challenge of origin 3957669562, copying rule 1. The observer runs in
a disposable CPU build. No decision or inheritance was changed in the
simulation. The [birth census](../routes/PROTOCOL.md) established the
number of B−C agents before this observation. This is one selected
population with shared ancestry.

A, B and C denote the last three end-of-tick energies, newest first.
For a B−C agent, a positive third-row value adds its seven motor
coefficients multiplied by 96. A negative value subtracts them. The
private comparison sets this term to zero. It keeps the updated site,
native decision features, key, all other rows including downstream
effects, and first-maximum tie rule. The controller acts on the actual
unmodified scores. Every factual prediction is checked against the
action and signed intake recorded after execution. For gather/rest
switches, the reported immediate difference is signed intake minus
one for gathering, reversed for resting. Upkeep is unchanged. The
difference leaves out later depletion, death, mating and offspring.

The paired test uses only observations where a same-site harvest two
ticks earlier had a simple energy identity, described in the protocol.
Change C alone so that the same B could have followed an equally large
harvest of the opposite sign. Re-evaluate only this row's direct vote.
These histories test discrimination at fixed other inputs. They need
not arise in a real life.

## Reproduce

From this directory, the first command verifies the compact tables
without running a simulation. The next two replay both serial CPU
builds, in order, and check every regenerated table against this study.

```bash
python3 -BS verify.py
work="$(mktemp -d)"
python3 -BS run.py "$work/replay"
python3 -BS verify.py --inputs "$work/replay"
```

[run.py](run.py) installs a passive [observer](observer.hpp) in the
historical CPU driver. It checks all historical counters and the five
archived hashes, then compares the observed terminal state byte for
byte with the ordinary intact replay. The alternate build uses different
compiler flags and the other implementation of the mating predicate.
Both builds must agree on every raw file. The originals stay in the
chosen scratch directory. [verify.py](verify.py) reconstructs all child
profiles from parental strand choices, matches both realized and
possible pairings to the independent routes census and integrates
exposure by age from every entry and exit. It recomputes every focal
winner from the base scores and the physical row, including clipping.
The same observer reproduces the [earlier direct-vote sample](../function/data/audit.csv)
of a narrower marked group and its [paired tests](../function/data/probe.csv).

* [agents.csv](data/agents.csv) gives one row per focal agent. Step 0
  denotes entry at the fork. A birth on step t acts on t+1. The last
  action includes the death step. Ages count energy observations.
* [families.csv](data/families.csv) lists every birth involving a focal
  parent or child once. Each strand uses the [routes profile](../routes/analyze.py)
  with width capped at three and physical loci 0, 10, 19, 22, 31, 33,
  24 and 29. Indices a and b denote the two parental contributions.
* [other_matings.csv](data/other_matings.csv) covers the four further
  births with a B−C opportunity. [profiles.csv](data/profiles.csv)
  records profile frequencies and loss times, with zero meaning still
  present at challenge end. [access.csv](data/access.csv) counts
  possible strand pairings at the selected boundaries. This later
  analysis reuses the recorded whole-strand transmissions.
* [contexts.csv](data/contexts.csv) retains the earliest example, last
  step and count for each combination of agent, time window, maturity,
  sign, factual and alternative choices, same-site status and paired
  responses. For gather/rest switches the key also includes signed
  intake and hazard. The other numeric fields describe the earliest
  example. The base vector contains all seven scores after removing
  only the third row's direct vote. An unavailable paired test is −1.
* [windows.csv](data/windows.csv) covers all decisions by time window,
  cohort, maturity and row type. The final control row overlaps these
  counts and is excluded from all totals. [matched.csv](data/matched.csv)
  retains strata with both focal and comparison decisions. The two
  comparisons can share focal decisions. Ticks are counted within each
  cohort. The groups are `change` for B−C, `second` for −A+2B−C,
  `other` for other third rows and `absent` for shorter controllers.
* [receipts.csv](data/receipts.csv) binds each raw output shared by the
  two builds and each compact table to a SHA-256 digest.
