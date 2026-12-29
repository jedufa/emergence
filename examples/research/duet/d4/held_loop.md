# Replicating sensitivity to the seventh energy reading

Freeze this plan before new outcomes. [Isolation](isolated_loop.md) found
an unexpected advantage at four ticks per quality step and a small deficit
at 32 for the same selected origin. This tests transfer across new placements,
ranking phases and animals **within** that population. It cannot establish
independent evolutionary replication, a seven-tick forecast or learning.

## Design

Use the verified intact endpoint of 1140564972, offset 16, tick 72,000,
field 1325474834. Require the previous checks on all 469 living donor rows.
Exclude the first assay’s 16 donors and four sites. From those remaining,
take the first eight donors and first six sites by ascending SHA-256 of
`d4/held-loop/v1/label/seed/value`, breaking ties numerically. Use `donor`
and the numeric UID or `site` and the numeric address, decimal throughout.
No sampling by effect, activity, age, or survival in the new trials.

Cross all eight donors with all six sites and 12 new address permutations
on the unchanged 256-rank ring. Map m = 0 through 11 uses Fisher–Yates
stream `0xd4000030 + m`. Change the original starting phase by 1 plus the
big-endian integer SHA-256 of `d4/held-loop/v1/phase/1140564972/m` modulo
255, replacing m with its decimal value. At tick t use ring displacement
`7200 + change + floor((t + (m % 4) * rate / 4) / rate)` with rate 4 or 32.
Thus rates share the initial hazards and fractional phase within a step,
with three maps per quarter. Assign zero-based native slot
`4 + (site_rank + donor_rank + m) % 6`, ranks starting at zero. Each donor
at each site uses every slot twice. This separates slot-specific fees from
starting geography in the pooled results. The design does not fully cross
slots within each map.

Use the [previous clean fixtures](isolated_loop.md), with energy 30, health
100, age and private state zero, natural re-expressed donor policy, traits
and two self-inhibiting rows. Run 192 ticks or until death, ordinary slow
renewal, risk 384, no growth seasons, mates, competitors, mutation or births.
The true circuit updates normally. Preserve native decisions and full fees
in all arms. Modify only the private term used at scoring, on both rows.

- Intact.
- Flatten the seventh most recent completed energy reading E7 to E6.
- Reflect it in the opposite direction to `max(1, 2*E7 - E6)`. At 192
  ticks and at most seven units per bite this fits signed 16-bit energy.
  Record clipping. A synthetic score input need not be a feasible history.
- Use only two, three, four or six recent readings replayed from zero,
  limited by true age. Also use zero private state or constant readings of
  30 from birth (age parity).

Both lag arms leave the earlier prefix and other readings unchanged and act
on each eligible decision from age seven. Each arm has its own future food,
movement, death and costs. On intact paths also measure the immediate native
winner for each lag change at identical physical state and fee. Count
eligible, changed input, changed private score, changed action and both
gather directions. Check each arm’s first physical divergence against this
same-state probe. These checks do not turn repeated observations into
independent trials.

## Decision rule and reporting

Primary contrast is intact minus flatten at four ticks per step for survival
count and total living energy at 192 (zero if dead). Expect both positive and
both contrasts larger than at 32 ticks. Report the two rate contrasts and
their difference on each paired map. Call the earlier pattern reproduced
only if all four pooled inequalities hold and each holds strictly on at least
eight of 12 maps. Ties do not count as wins. No requirement of a reversal at
32. Report failures and ties. This threshold is descriptive, not a population
significance test. The 12 layout pairs share one ring, donors, sites and
fee streams. The 576 matched trials per arm and rate are dependent copies.

Report wins and losses within pairs, signed energy, positive terminal gains,
physical costs, harvest, movement, exposure, score and action changes for
all arms. Include map and phase-quarter results. Check primary contrasts
after leaving out each starting site, slot and donor in turn. Report ranges
and signs across omissions, without identities. Describe absolute directions
by site and slot in aggregate. Report whether reflection helps or hurts and
whether the simpler arms equal or exceed intact. A result shared by shorter
controls weakens the case for sustained memory. An intervention can damage
a useful alternating signal without showing a specific older observation
was predictively informative.

Use one CPU process at a time and two serial builds. Require identical private
tapes and independent checks of hazard assignment, fees, movement, harvest,
signed energy, survival and the alternating recurrence. Retain all 10,368
trials per build including early deaths, at most 1,990,656 decisions per
build. Keep raw records outside the repository. Publish population aggregates,
checksums and code only. No new origins or GPU execution.

```sh
python3 -BS -m examples.research.duet.d4.held_loop ../private/t2/residual ../private/t2/held/full
python3 -BS -m examples.research.duet.d4.held_loop --verify ../private/t2/held/full/aggregate
```
