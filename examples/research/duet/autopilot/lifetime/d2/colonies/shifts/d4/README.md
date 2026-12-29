# The ability to change actions travelled more reliably than the benefit

29 December 2026 · [Analysis plan](PLAN.md) · [Results and source digests](results.json) ·
[Earlier two-reading test](../../../two/README.md) · [D2](../../../../../../../../../ROADMAP.md#d2-learning-within-one-lifetime)

**In 87 of 161 origins, both short-memory interventions changed at
least one action path in every setting. Just one origin gained energy
over both alternatives everywhere. In that case, disabling private
output entirely did better in every setting.** Keep the silent
comparison alongside both short histories. A useful test of whether
the machinery affects a decision is a weak test of whether it helps.

This reanalysis uses the [D4 CPU transfers](https://github.com/jedufa/emergence/tree/5fbb4b28679a34d2a80c51bdbebe2c54cc256797/examples/research/duet/d4/data/second_panel).
Of 1,024 assigned origins in b09–16, 863 died before sampling. The other
161 contributed 16 inherited controllers at four starting sites. Each
isolated copy began with zero private state. No reproduction or mutation
occurred in these copies. The archive has 206,080 trials, grouped into
one comparison per origin per setting. It cannot identify which
individual or site drove an advantage.

## What carried over?

A win requires greater total living energy after 192 ticks intact than
with either of two shorter readouts, latest only and last two. A tie
with either fails. Death earns zero. The interventions rebuild private
scores while preserving normal updates and charging for the original
circuit. The initial setting grouped food quality for eight ticks on
map 0. Interleaving advances every tick. Map 1 changes which quality
sequence appears at each address.

| Setting | Wins in 161 | Wins among the original 23 | Conditional rate and 95% Wilson interval |
|---|---:|---:|---:|
| Original, G0 | 23 | 23 | By selection |
| Map change, G1 | 16 | 8 | 34.8% (18.8–55.1) |
| Schedule change, I0 | 24 | 5 | 21.7% (9.7–41.9) |
| Both changes, I1 | 30 | 9 | 39.1% (22.2–59.2) |

Across the four settings, 57 origins won somewhere, 104 nowhere.
Nine original winners failed everywhere else. The single consistent
winner, 1179144142, also avoided any survival deficit against the two
short controls. It came from a population that went extinct.

| Intact advantage in 1179144142 | G0 | G1 | I0 | I1 |
|---|---:|---:|---:|---:|
| Energy against latest | +612 | +204 | +351 | +253 |
| Energy against two | +525 | +204 | +238 | +194 |
| Energy against silent | −129 | −15 | −649 | −197 |
| Survivors against silent | −7 | −3 | −7 | −3 |

Silence removes private contributions to action scores. It retains
ordinary inputs and fees. A separate control misreads the last eligible
bite. Requiring strict energy wins against both additional controls
left ten original winners. Three repeated under both changes. None
succeeded in all four settings.

## Two comparisons specified before this recount

1. Across all four starting settings, nine origins showed greater
   consistency across maps, three across schedules and 149 tied. The
   net was +3.7 percentage points per entrant (simultaneous conservative
   95% interval −4.4 to +11.6, adjusted sign probability 0.292). Only
   origins winning in two adjacent settings distinguish the directions.
2. With both changes, original winners succeeded 9/23 times versus
   21/138 for the others. The difference was +23.9 points (−8.4 to
   +58.2, adjusted Fisher probability 0.033). Omitting any one block
   gave +20.8 to +26.5 points. Excluding all three original population
   survivors left 9/22 versus 20/136.

The two-sided exact tests adjust for two comparisons. The simultaneous
intervals project four equal-tailed exact binomial intervals by
subtracting opposite ends. This conservative construction can include
zero even when a conditional test rejects. The archive was previously
inspected. These are exploratory associations.

**Much of that second contrast disappears when comparing origins whose
actions actually responded.** The same 95 origins showed some score
change under each intervention in all four settings. In 66 this joint
condition never held. Among the 87 with changed paths under both
interventions in G0, the comparison becomes 9/23 versus 20/64, a
difference of +7.9 points (unadjusted Fisher probability 0.607).
The changes need not involve the same individual. Restriction on
observed actions selects a subgroup and cannot identify a causal pathway.

## Opportunity, structure and costs

- All origins had at least one sampled donor with private computation.
  Of populations with a direct directional comparison in the first
  two rows, 4/15 won initially and 12/15 somewhere. The corresponding
  counts are 4/8 and 7/8 for wider-only comparisons, and 15/138 and
  38/138 without either. These are entry population labels. Individual
  donor circuits are unavailable in these tables.
- At the four fixed starting sites, both schedules planned 44,912
  hazardous site-ticks out of 123,648 on map 0. The number of changes
  in hazard status rose from 6,811 to 56,721. Actual exposure was
  35.6% and 35.1% of live ticks. Under grouping, switching maps retained
  5/17 original wins where planned risk rose, 2/5 where it fell and
  1/1 where equal. Movement, site differences and mortality prevent
  isolating one cause.
- Against the stronger short alternative, the initial 23 winners
  gained 5,198 in signed intake. Action costs reduced this by 1,377,
  circuit charges by 121 and the adjustment for terminal balances by
  248, leaving 3,452 living energy. Cancelling recorded charge
  differences on the observed paths changes the number winning
  everywhere from one to three. The arithmetic includes charges on
  lives that ended. It cannot estimate survival under free computation.
- In the paired community tests, the original 23 winners had more
  direct births intact in six origins, tied in 14 and lost in three
  at pressure 384. At 288 the counts were 5/12/6. Only the latest
  readout was available as a community comparator.

## If the simpler rule must be chosen in advance

This [follow-up](CHOICE.md) was designed after the preceding analysis.
An observer picks the highest-energy rule on the source among silent,
two readings and latest. Ties use that order. The expanded choice
admits intact only on a strict source win. Both decisions are fixed
before scoring the target. No such observer acts inside the simulation.

For G0 to I1 the observer chose intact in 16 origins. Ten gained energy
and six lost against the frozen simpler choice. Three of the ten failed
against the best simpler alternative chosen after seeing the target.
The expanded choice gained 1,140 living energy and 15 survivors overall
against the original choice, yet lost 3,021 energy and 56 survivors
relative to using silent everywhere.

With each setting used once as source and both factors changed, adding
intact gained 6,047 energy and 28 survivors over 41,216 target trials
per strategy. Summing within origin first gave 21 wins, 123 ties and
17 losses (+2.5 points, conservative 95% interval −9.5 to +14.4,
exact sign probability 0.627). Relative to always using silent, it
gained 5,108 energy and lost 47 survivors. In the separate earlier
20 selected origins, adding intact lost 110 energy and two survivors
relative to the simpler choices. No universal selection rule follows.

## Reproduce

Run from the D2 repository with Python 3.10 or later. The optional
last command requires the [D4 directory](https://github.com/jedufa/emergence/tree/5fbb4b28679a34d2a80c51bdbebe2c54cc256797/examples/research/duet/d4)
at this revision, supplied as D4. It rebuilds both compact tables,
checks 46 input digests and verifies the planned fields.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.d4
python3 -BS -m unittest "$m.test_portability"
python3 -BS -m "$m.study"
python3 -BS -m "$m.study" --source "$D4"
```

[Main settings](settings.csv) and [earlier selected settings](earlier.csv)
contain one row per origin and setting. Margins, survival and debit
are intact minus the named comparator. Score counts mark decisions with altered private scores. Action
counts mark copies whose choices diverged. The final four terms are signed
contributions against the stronger short rule. Patterns in results
use G0, G1, I0, I1. Sign triples count wins, ties and losses.
The reconstructed stationary counts agreed with the original field
generator for all 644 settings. A separate SQL recount verified the
primary counts, single consistent winner and frozen choice contrasts.
