# Can an individual learn what a pause predicts?

29 December 2026 · [Roadmap](../../../../../../../../ROADMAP.md#start-here) · [Earlier case](../extra/witness/README.md) · [History test](archive/PLAN.md)

The earlier controller always changed preference after an interruption.
Give each newborn a private rule. In a stable interval a pause leaves
the paying scent alone. In a reversing interval a pause changes it.
The other cells do not share the answer. Can spontaneous mutations
produce a cell that uses the outcome of an earlier pause to interpret
the next one?

## Population experiment

Use 512 fresh, independent random pools numbered 6000000 through
6000511. Each starts with the same 256 random duplicated two-state
threshold controllers across six conditions. Keep the 60-bit four-state
representation, inherited action rows and six destinations per state.
At birth reset private state to zero, choose the paying sign and
the rule independently and fairly. A new individual must discover
its own circumstances. Each signed offer presents either scent
independently and fairly. With probability 1/5 it is followed by
one blank. Before applying each interruption the rule changes with
probability 0, 1/16 or 1/2. With no change, the rule drawn at birth
persists. With fair resampling, earlier gap outcomes cannot predict
the next change. No other changes of food in this first study.

The update sees only the current private state, cue and whether energy
rose. Each tick costs one, gathering costs another one, food adds eight
or subtracts eight. Trying to gather on blank loses eight. Death at
zero. Allow time for repeated encounters with starting energy 64 and
division at 128, giving 64 to a newborn. No hard age cap, selection
by score, preselected controller, injected policy, migration or rescue.
One 1/4 chance of a uniformly chosen point mutation per birth. Reject
invalid action rows. Admit a newborn to a uniform free slot or replace
a uniform occupant as in the earlier experiment. At every update
either use the extra bit or mask it off. This paired comparison has
equal storage, update costs, random mutation opportunities per birth and
initial behavior. Realized births and food draws can diverge.
Use all six combinations. Preserve losses and outcome distributions.
Checkpoints at 4,096, 16,384 and 65,536 ticks, stopping at extinction.
Keep a uniform resident draw independent of reproductive success in
each occupied population, plus all distinct resident types and counts.

## Frozen discovery questions

A history hit requires all eight paired contexts of the
[separate experiment](archive/PLAN.md) at one blank in each gap.
The uniform draw is primary. Secondary discovery counts include
all final residents, counting each assigned pool once if any qualify.
An extinct pool counts as a miss. A founder using only the original
two states cannot hold two independent binary distinctions at once.
Verify absence explicitly or by an exhaustive reachable-state bound.

1. Predict at least one final draw with the full capability in the
   slow-change arm with four active states. Look for an independent
   second pool. Score every arm and earlier checkpoint separately.
2. Predict more final hits in the active slow arm than in its masked
   partner and than in the active fair-resampling arm. Require positive
   paired directions and two-sided exact sign probabilities below
   0.025 for each. With 10% discordance and an 80% favorable share,
   512 starts give about 98.4% unconditional power per comparison.
   Sparse hits can easily leave this inconclusive. Keep zero counts.
3. Separately test whether more active than masked worlds have a higher
   birth count under slow change. Report all ties, occupancy, deaths
   and replacement. Births alone can reflect turnover. This is a
   descriptive comparison separate from the history tests.

The full four-state control can track a preferred sign and a hypothesis
about what a gap does. After a harmful gather it flips both. It changes
preference on a blank only in the reversing mode. Its representation
motivates the test but never enters a population. Test this and simple
rivals offline. Responses can also arise through fixation of a heuristic,
even if scores improve. A diagnostic hit leads to independent voluntary
trials with two rule changes, new schedules, simple rivals, earned
feedback, energy and causal interventions. Freeze those trials separately
before inspecting their results. Failure here cannot establish impossibility.
