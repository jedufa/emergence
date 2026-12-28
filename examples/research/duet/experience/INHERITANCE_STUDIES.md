# What a pause reveals about memory

**New CPU investigation, 28 December 2026.** [From two inherited
copies to an evolved three-tick delay](duplication/DISCOVERY.md) follows the 365
marked entries, compares observation and memory changes on 448 distinct
starting keys and tests which calculations changed actual decisions.
The earlier experiment follows below.

The latest balance might be exactly the same as the one before it.
That can happen when an agent stays put and rests. Looking one step
further back can tell the agent whether the meal before the pause
was good or bad. The artificial world has two interleaved food
streams. Waiting one step can bring the same stream back.

## What happens when we hide the earlier balance?

We took 19 populations that had already survived to step 72,000.
They came from two earlier experiments with 1,024 random starts
each, excluding one origin previously selected for a different test.
We stopped new mutation, allowed reproduction and sent each population
into three new food fields. Every agent still recorded its real energy
after each step. Only the balances used in scoring an action changed.

| What the controller saw | Populations alive after 14,400 further steps |
| --- | ---: |
| Real history | 57/57 |
| Second balance in place of third | 0/57 |
| Same replacement only when the latest two agreed | 0/57 |
| Same replacement only when the latest two differed | 57/57 |
| Fifth in place of fourth, with or without either condition | 57/57 in each of three arms |

The independent units were **19 origins**. The first paired test
compared genuine with equal-only and the second compared unequal-only
with equal-only. Both gave 19 wins and zero losses for third-balance
replacement, adjusted p = 0.00001526. Both fourth-balance tests tied.
The [forecast](natural_ties/SURVIVAL.md) anticipated the third-balance
losses for only four origins. The 15 misses are part of the result.
These tests tell us what established survivors used. They cannot
tell us how often the behavior emerges from random starts.

### Is each tied decision worth more?

[Matching the interventions](natural_ties/matched/README.md)
changed the picture. On 57 further fields, we changed the same
number of actions on both sides at every tick. The tied group
lost 11 populations, all from six origins. The unequal group lost
none. This survival comparison missed its threshold after correction.
Matching the direction too, for example replacing a gather with
a rest on both sides, left all 57 populations alive in each group.
This stricter rule also cut the number of changes per side from
6.23 million to 3.53 million. Both interventions reduced total activity
on ties relative to intact histories. Neither established greater
loss per changed action on ties than off ties.

The intact populations showed a striking sequence. In sampled
decisions after harvesting and pausing on the same site, agents
gathered again **93.66% after a gain and 0.07% after a loss**.
A gain and pause accounted for 8,560,184 of the 8,565,993 tied
gathering actions that the substitution would have turned into
rest. Repricing those meals with the intervening food sign changed
their net intake from +33.08 million to −4.98 million energy units.
This last calculation held the harvest amount fixed. A controlled
change to the underlying food process is still needed.

## What does a duplicate contribute?

The [three growth rules](duplication/README.md) each took 128 of
512 starts into higher risk. Blank growth produced 14 survivors,
exact copying nine and random signs six. Neither depth, behavioral
response nor survival showed a reliable advantage for copying.
Substituting the third balance lost all nine copy survivors. The
paired result passed with adjusted p = 0.03125.

One population in the copy arm died after removing the remaining
marked inputs once. That comparison failed across the full panel.
The [new food fields](duplication/withdrawal/README.md) revealed a
consistent effect **within this selected history**. Population
3957669562 survived 15 of 16 fresh fields intact and none after
removal, adjusted p = 0.000122. The selected random-sign population
survived eight intact and seven after removal.

**The location mattered.** On the same 16 fields, removing only the
365 marked entries at the third physical row from 246 agents led
to extinction in all 16. Keeping those entries while removing the
other 1,308 gave survival in all 16. This includes the one field
on which the intact population died. All unmarked wiring remained.
The [four conditions](duplication/withdrawal/follow.csv) localize a
dependence to one group of coefficients. A row is a location in the
controller. Its number alone does not say how far into the past it
reads. These later comparisons reused known fields.

The [early traces](duplication/activation/README.md) identify how
a copy with no output initially can affect a later choice. In one
case a copy passed through two transmissions with all of its output
weights still zero. The opposite strand supplied the gathering vote.
Replacing just the inherited row switched the action from gathering
to attack. Adding it to the matched blank controller did the reverse.
Of 69 such single-row cases in the copy arm, eight had a motor
contrast only on the opposite strand. Sometimes the same newborn
write arrived twice by different paths. In eight copy cases either
path alone sufficed for the observed choice.

### A mechanism worth testing separately

In [82,645 eligible controllers](duplication/access/SPLIT.md)
a copied input pattern made new distinctions easier to reach than
a blank row. With one incoming edit and an output enabled, 8.45%
of proposals separated two histories indistinguishable by **all**
old signs on a wide test grid. Blank gave 2.87%, random signs
8.67% and randomized positions and signs 8.94%. Results depended
on the energy grid and on exactly what had to be distinguished.

There is a [different way to make a copy](duplication/access/decisions/RESIDUAL.md).
It keeps the template intact, expresses the copy relative to its
current template and adds a vote only for a difference between the
two or for an independently changed output. This preserved all scores
at creation and removal over 253,224 constructed comparisons, even
with changes of partner. These are repeated checks of a mathematical
property. No simulation of evolution with this operation has yet
measured survival, competition or cost.

A [single input edit](duplication/access/decisions/PAST.md) could
distinguish two recorded sequences that gave the original controller
identical votes. With balances 34, 28, 36 and 34, 28, 29 it originally
chose attack on both. The new connection let a spare combine the latest
two changes. The spare now read 34−36 in one case and 34−29 in the
other. The edited controller gathered in the first case and attacked
in the second. Across one selected archive, 90 of 2,160 input proposals
split the winner between previously indistinguishable histories.
They covered five agent IDs. No output-only edit could do this,
although 230 of 2,520 changed an observed action.

## Does keeping a strand together protect an adaptation?

[Both rules survived 50 of 972 new challenges](linkage/README.md).
Keeping each parental memory strand intact won twice and exchanging
rows won twice. Both survived 48 times. The independent starting
populations number 1,024, including 781 failures before the challenge.
All six planned comparisons missed. This was an active manipulation.
Exchanging rows changed 467,018 sampled choices. Five selected
differences in survival on original or new fields could each be
traced to an individual transmission. None passed its test on
16 additional paired food fields per case.

Consider [one birth](linkage/pivot/EXAMPLES.md). A gathering
weight and a sensor arose 760 steps and four transmissions apart.
Exchanging one inherited row moved both. At the child's first
different choice, gathering trailed resting by 93 points. The two
changes together added 96. Testing all eight combinations showed
that both were needed and a third change was dispensable. All
six balances were 70. This vote alone could be a constant bias.

The two versions produced 405 agents versus extinction on the
discovery field. When the food after that birth changed, four
fields favored each version, seven sustained both and one lost
both. This is strong evidence for how that **decision** changed.
The apparent survival advantage did not repeat.

## Would lower costs allow more memory?

The [separate seven-step task](headroom/from_birth/transfer/README.md)
had prepared foragers, a clock and a supplied signal. The behavioral
forecast fixed before looking at outcomes caught 40 of 42 survivors
among the 256 half-price starts. It missed two and gave five false
alarms. An anatomical depth threshold caught 41 with eight false
alarms. The accuracy difference missed its planned threshold.

Only the 64 matched starts test the change in price. Halving the
charge probability raised the mean share with paths at least seven
positions deep from 4.89% to 14.25%. Total width over decisions grew
55%, so energy expenditure on storage fell only 22.5%. Survival rose
from four to seven, with six cheaper-only and three standard-only.
That survival difference was inconclusive. Removing the
[one reused identifier](headroom/from_birth/transfer/OVERLAP_PLAN.md)
changed none of the six decisions.

The [price crossover](headroom/from_birth/transfer/switch/README.md)
separated charges before and after the increase in risk. Half
price during development alone left five survivors, half price
during the challenge alone left four. Two starts survived only
with half price throughout. None of the eight planned comparisons
of survival and duration passed. Omitting the shared key left those
decisions unchanged.

## What to build next

1. Reconstruct the surviving copied inputs in 3957669562. Trace the
   365 entries back to writes and both parental strands. Separate
   sensory coefficients from incoming links, reconstruct first
   affected decisions and test a matched removal elsewhere. Fix
   independent unused fields and a threshold before repeating the
   four conditions. Do not select or reward a desired output.
2. Test the timing explanation directly. In new untouched survivors,
   preserve food amounts and marginal risk while breaking the
   association with the same site two steps earlier. Log the actual
   change in association. Test the survival cost of hiding the
   third reading before and after the change. Include the same
   action transitions and a stream-preserving control.
3. Keep the existing rules as controls. For a terminal relative copy,
   specify the behavior under a missing template, a second copy at
   the same index, deletion and offspring with different partners.
   Compare it with wiring the same number of randomly chosen inputs.
   Match width, allowed output gain and cost. Use outcome-blind draws.
   Test decision changes before spending another full survival panel.
4. Investigate establishment separately. The current random-policy
   studies still used early mating assistance and shared storage costs.
   Track missed reproduction, premature losses and the time when spare
   wiring first becomes usable under less assistance. Preserve every
   failed founder. The ability to evolve the mutation rule, larger
   networks and individual learning remain open.

All interventions used CPU research drivers. No target behavior,
memory score or performance bonus chose the duplications or inheritance
switches. A supplied task and selection of survivors for diagnosis
are identified separately. These observations establish neither
individual learning nor general intelligence.

[Study receipts](MEMORY_PROTOCOLS.csv) · [Verification and interruptions](MEMORY_AUDIT.md) ·
[Interactive examples](memory_view/README.md) · [Previous results](INHERITANCE.md)
