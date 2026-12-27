# A birth can lead nowhere

In all 64 worlds started from an exact native row, the initial population
had children. Across **472 births, no child became a parent**. The longest
chain had one generation. All 64 populations died within 823 ticks,
median 489. This occurred despite enabling a larger mutation repertoire.
In 21 worlds at least one child grew a wider circuit. Its copy had
nowhere to go.

We tested the [12 initial conditions](PLAN.md) at commit
09634abec41357afbbf8198e0b950889fdd6ba90. Every world used the new
CPU foraging ecology and one blank mutable unit. The bare group has
the same initial state bytes as the native W32 initializer. The new
transition rules apply from the first tick. None of these 768 paths
are the original production history.

## First 2,400 ticks

Entries below are counts out of 64 paired origins. Each cell gives
**at least one birth / a child reproduced / anyone alive at 2,400**.
Original balances are 160 to 191 apart from two balances of 300.
The scattered layout also clears all non-sex traits.

| Balances and layout | Bare | Unforced | Forager |
| --- | --- | --- | --- |
| Original, original | 64 / 0 / 0 | 64 / 53 / 1 | 64 / 64 / 64 |
| Original, scattered | 49 / 0 / 0 | 64 / 38 / 0 | 64 / 64 / 64 |
| 30, original | 0 / 0 / 0 | 37 / 13 / 0 | 64 / 64 / 64 |
| 30, scattered | 0 / 0 / 0 | 24 / 2 / 0 | 64 / 64 / 64 |

Rest permits automatic mating with a compatible neighbor who also
rests. The initializer gives each agent one strongly preferred action.
A founder endowed with reserves can rest and reproduce immediately.
Its child starts at 30 and must reach 60 before its own first payment.
The child must both obtain energy and rest near a compatible partner.
The barrier is especially clear at 30 where **no bare-policy world
even reached the first birth**. Birth-only variation cannot fix that
state. More generations requested at launch would not produce them.

Removing just the forced action weights while keeping the original
layout, reserves and traits raised second-generation incidence by 82.8
percentage points, adjusted bootstrap range 68.8 to 95.3. It did not
establish an advantage in early survival. Only one unforced world
persisted through tick 2,400. With initial energy 30 and the scattered
layout, only two unforced worlds produced a grandchild. That difference
from zero was unresolved. The prepared forager improved both measures
over the unforced condition across the four settings. Identical sample
proportions give degenerate bootstrap intervals. They do not imply that
outcomes outside this panel are certain.

## One exceptional world

Only the original-reserve, original-layout bare and unforced groups were
scheduled for 72,000 ticks. Unforced index 57, seed 2001120458, continued
through an increase in spoilage at tick 57,600. It ended with all 512
slots occupied after 209,040 births and a maximum parent-to-child path
of 953. Its founder policy contains no prepared foraging rule. The
sensor and the possible extra controller remain part of the design.

The first birth came at step 2. A wider chromosome appeared at 11.
A child became a parent by 59. The first path spanning two inputs
came at 2,702. Establishment preceded that capability.

This case motivated the [early-family trace](../spark/README.md),
the [fresh replication](../unforced/PLAN.md) and a [conditional test
of recent history](../horizon/PLAN.md). The single case was chosen for
survival. It is not representative. Reproduce the intact case from
the repository root without a saved population.

```bash
python3 examples/research/duet/experience/one_world.py
```
