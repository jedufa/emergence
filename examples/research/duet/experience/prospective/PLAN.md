# Does an early promising mutation matter outside the chosen family?

## Before fresh origins

The [edge63](../edge63/README.md) birth was picked by tracing survivors
backward. Here a newborn is chosen at birth without consulting its future
or the fate of its family. Test all 32 seeds `3670000003 + 7919 * i`
for i from 0 to 31. Each is a fresh ordinary-block, prepared-forager
world under the [empty](../empty/PLAN.md) rules. Start 256 agents at 30
with no added memory genes. Use both native and additional mutations,
a ceiling of six, minimum width zero, balanced growth and loss at
24/1024 each, and 8/1024 point mutation per present locus. Risk rises
from 144 to 384 per 1024 after 57,600 ticks. End at 72,000 or extinction.
Keep all seeds, ties, losses and missed opportunities. Identical technical
retries only. No replication count includes a branch or individual.

## A prospective test applied before the first action

Consider births during the initial 57,600 ticks only. At a tie, take
the growth engine's existing birth callback order (increasing slot).
Inspect point changes retained after resizing in either extra strand,
in order of strand and then physical address. Compare to the actual
transmitted parental copy. All other changes in that child stay in place.

Score the newborn on six hypothetical pairs, using terminal energies
24, 40, 56, 72, 88 and 104. Earlier observations equal that terminal
energy except the penultimate, which is five below it for a gain of six
or seven above it for a loss of six, each with a one-unit debit.
Rebuild memory from zero using six readings per history. Use the actual
native birth context, with the terminal energy substituted in the native
score. Use the birth key for both sides of any tie. Count gather on gain
only minus gather on loss only over these six pairs. These artificial
histories may never occur. No synthetic reading enters the real world.

A birth qualifies when the actual signed score is strictly positive
and reverting one retained point change would give a nonpositive score.
Take only the first such change per birth. No special address, sign,
founder or eventual survival is required.

* **Intact** records the qualifying births without changing any.
* **First** prevents only the first qualifying point change.
* **Repeated** prevents one such change at every qualifying birth.

After a prevention, re-express the newborn with empty working state.
All other edits and later dynamics proceed. The interventions end at
the risk increase. Check agreement on the first eligible birth across
arms and on all complete windows before it. Compare intact simulation
with the ordinary empty implementation on a development seed.
Tag the selected physical locus in all arms, following either copy
while the address is retained, even through changes of value. Deletion
breaks the tag. Count its copies at the shock and end, and children
of the original selected carrier. Re-score that carrier's upcoming
actions in private copies with and without the edit on its experienced
history to distinguish a hypothetical switch from an encountered one.

## Evaluation

Use two-sided paired exact sign tests, ignoring ties and multiplying
each p value by four, capped at one. Use family threshold 0.05. Compare
intact to first and to repeated on each of two outcomes.

1. Survival at tick 72,000.
2. Signed response on real contexts in the last three 2,400-tick mild
   windows. Pool eligible probes within each origin and arm using the
   existing [growth procedure](../growth/PLAN.md). Divide gather after
   gain only minus gather after loss only by the number of eligible
   probes, or zero when absent. Compare fractions exactly.

Report first-birth and intervention counts, first-carrier behavior and
transmission, directions of paired changes and mean outcomes. Other
measurements are descriptive. A repeated veto changes the mutation
supply in one specific way. It leaves routes via inheritance, native
mutation, other balance ranges or contexts, and post-shock edits.
A first-only result measures the total effect of that event including
later changes in mating and site use. Neither design estimates the
frequency of the exact native-founder discovery in unprepared worlds.
