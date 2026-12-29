# When does a bad meal outweigh two good ones?

29 December 2026 · [Roadmap](../../../../../../../../../../ROADMAP.md#start-here) · [Earlier study](../README.md) · [Plan](PLAN.md) · [Repeat](REPEAT.md) · [Reproduce](REPRODUCE.md)

**An evolved cell sometimes gave a food another chance after a loss,
depending on when it had last received good evidence.** We found this
response much more often in worlds where a pause could make the
earlier evidence stale. A simple four-state rule still did better over
a lifetime.

Consider two copies born with the same controller. One has a good
meal, waits through a pause, has another good meal and then a bad
one. The other has both good meals, waits through the same pause
and then has the same bad meal. All meals are voluntary and on one
food. At the end both copies have the same age, energy, sequence of
payments and number of gathers and refusals. The first keeps trying
the food. The second switches. When the last meal pays instead,
both keep trying.

## Why the timing matters

Each signed offer presents one of two foods. A hidden rule determines
which normally pays. An independent one-in-eight error can reverse
the payment. Every offer has a one-in-five chance of being followed
by one to five empty ticks. No cell receives the rule, an explicit
clock, a probability or a reward for passing a diagnostic.

- **Between** allows the rule to change only between adjacent offers
  without a pause. A pause preserves the rule.
- **After** concentrates the same scheduled risk immediately after a
  pause. A recent quiet interval can make accumulated evidence stale.

Both schedule one change per 32 offers on average. The actual rates
were 3.140% and 3.060%. Birth, mortality and displacement affect
which histories are realized. An observer who knows the After law
predicts that the original food will pay at the next immediate
opportunity with probability 69.3% in the first history and 43.3%
in the second. In Between both predictions favor staying.

## What evolution found

Each of 1,024 unselected populations had a common 65,536-tick warmup
and two continuations of up to 262,144 ticks. The continuations
recorded 116,606,623,469 individual decisions and 1,074,641,188 births.
The unit of replication is a starting population. All assignments
count, including extinctions.

| Test | Between, first 512 | After, first 512 | Between, next 512 | After, next 512 |
|---|---:|---:|---:|---:|
| Population contains the full earlier response through delays 0–5 | 6 | 1 | 10 | 1 |
| One uniform final draw responds to pause placement | 12 | 162 | 19 | 147 |
| Population still alive | 438 | 439 | 429 | 432 |

[Population results](pooled.json) · [All placement screens](placement.json) · [Uniform draws](draws.json) · [Definitions](PLACEMENT.md)

The [original primary test](PLAN.md) required a graded response to
successes, a difference from reordering earlier payments and retention
through every tested delay. It favored Between 16 to 2 across both
cohorts. All 18 discordant pairs survived in both conditions. The
two-sided exact paired sign probability was 0.00131. Only three
uniform draws in Between and none in After passed this demanding
test. Population survival itself was similar, 867 versus 871.

The simpler placement response was a follow-up. We fixed a new
prediction before inspecting the repeat. Its difference in uniform
draws was 25 percentage points in the repeat, exceeding the specified
ten points. Of 512 paired starts, 140 favored After, 12 Between and
360 tied. All 309 After responders across both cohorts kept their
preference when the third meal paid. Of those, 279 switched on a
second consecutive loss after tolerating the first. In Between the
corresponding counts were 31 and 29. This can be done with a small
state machine. It does not imply a subjective sense of confidence.

## What the choices bought

- [Actual encounters](EXPOSURE.md) show that the timing response
  earned more energy than either fixed choice on 5,439 qualifying
  After offers. The sign reversed against staying in Between.
  The strict cases were concentrated in few populations and the
  repeat advantage over staying disappeared with equal pool weights.
- [Held-out lives](utility/README.md) tested 32 selected examples
  on 2,048 schedules per test environment. In After, real feedback
  beat independent decoy feedback by 54.48 accuracy points at home
  but trailed the strongest simple policy by 3.07. Scoring includes
  missed offers after death. None passed the joint ten-point and
  energy criterion. Useful feedback alone is a low bar.
- [Two earlier families](FAMILIES.md) show how the value of retaining
  experience over a pause depends on its meaning. One effect clearly
  reversed in competition. [Transmission](TRANSMISSION.md) explained
  more of the timing contrast than the original resident's own use
  in both examples. The inherited object is the rule. The child's
  private state starts at zero. An [exact survival calculation](../richer/delay_audit/README.md)
  corrects an earlier small-sample interpretation.

## How a single controller does it

One [selected example](order/README.md) responded both to moving
the pause and to changing the order of earlier payments at a fixed
pause. Among 160 legal single-bit neighbors, separate edits removed
one response while preserving the other on those histories. The
specific order effect did not recur in the second After screen.
In [8,192 possible futures](selected/README.md) removing the timing
response hurt its family in both ecologies. The other edit had little
detectable effect. Neither demonstrates a unique causal history.

The [complete one-bit census](selected/access/README.md) then found
a way to extend protection to the second food. Bit 90 closed 95.4%
of the isolated energy gap to the best simple rule. In a
[new competition](selected/access/competition/README.md) the marked
family persisted in 464 of 8,192 possible futures with the change
and 102 without. This is a deliberately altered copy of one resident.
Descendants contributed to the effect. [Constructed duration rules](capacity/README.md)
also show what the available rows can express. The reference
populations received none of these interventions.

## Did evolution find that behavior on its own?

[Two earlier births](selected/access/natural/README.md) in the same
population had exactly the improved behavior, reached through bit
109 on different backgrounds. Both were displaced without offspring.
[Replaying each birth](selected/access/origin/README.md) gave no
clear advantage over its own parent. Both parents were already
slightly better in isolated lives. A useful edit of a selected
controller and an improvement along its actual ancestry are
different questions.

## A separate test in the spatial world

[ERG runs](native/README.md) covered 5,776 CUDA assignments and a
16-row CPU check. The same installed engine agreed on the matched
short panel. The custom nonspatial study above ran on CPU. It has
no corresponding installed ERG experiment.

In the spatial study most [first action differences](native/founders/README.md)
came before a signed meal. [Waiting for a meal](native/gate/README.md)
did little to rescue survival. [Keeping the first harvest row](native/fixed/README.md)
kept 384 of 384 tested worlds alive, but a [fixed gather preference](native/gather/README.md)
did as well and produced 9.2% more births. These diagnostic changes
ran on CPU copies. The spatial assay cannot yet distinguish learning
from a strong fixed preference by survival alone.

All counts are scoped to these experiments. The cohort ranges are
disjoint within the study. A complete inventory of private historical
allocations was unavailable. The results do not establish global
founder independence, a general learning milestone or qualification.
