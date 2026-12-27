# Can a birth unlock a second generation?

This is a descriptive pilot after seeing failures of the native start and
successes with lower intercept gains in the [gain panel](../bias/PLAN.md).
Fix this design before testing it. Reuse its 2,048 origin keys in order,
3300000041 + 32771 × i, i from 0 through 2047. These are matched replays,
not independent replication. Retain all starts. Retry only technical
failures on identical keys.

## What changes

Start each world with exactly the W32 initialized row, including its
original policy chromosomes, layout, traits and high reserves. Require a
byte comparison before any action. Start with zero added memory loci,
growth allowed from zero to six as in [empty](../empty/PLAN.md). Keep
the experimental energy, spoilage, mating and inheritance rules from
the gain panel, risk 144 per 1024 and all ordinary mutations. Every founder
keeps gain 32 for life.

Give each child a **separate scalar** multiplying the policy intercepts.
First pick one of its two parents equiprobably to donate that scalar.
On a redraw, replace it by a uniform choice among 0, 1, 2, 4, 8, 16, 32
and 64. Use three redraw probabilities per birth, 0, 16/1024 and
512/1024. Use a separate counter keyed by native tick key, domain
0x71d131, child UID, 0, 0. Use x bit 0 for donor, y low 10 bits for
redraw and z low 3 bits for the list index. Same-value redraws count as
attempts only. Keep the chosen value for life. Make no intervention on
policy alleles or the energy sensor. Do not select by fitness scores.
This is a supplied mode of inheritance. It is not a native W32 mutation.

Compare through 2,400 ticks, ending early on extinction. Record every
birth with both parents, donor, redraw and resulting gain. Compare each
arm with zero supply on any birth, any nonfounder becoming a parent,
a lineage reaching at least three generations, and survival. Count
distinct nonfounder parents at each gain. Separately count changes,
changed children that later reproduce and **direct copies** from
non-32 parents without redraw, including which recipients later reproduce.
A redraw to the same value does not qualify as a direct copy. Check
the control against all overlapping unperturbed first-window measurements
from the gain panel except its observer-only probe columns.

For a diagnostic of sufficiency, enumerate the **first** actual departure
from 32 in each high-supply world (earliest tick, then lowest child UID).
Rerun the same origin with only that child's gain altered and every other
individual kept at 32 throughout, including descendants. The targeted
birth must match exactly because earlier actual gains were unchanged.
Count any second generation and whether that child itself became a parent.
Include worlds without a departure as unchanged controls. Trace the first
successful example by key, if any. This diagnostic deliberately suppresses
transmission and repeated changes.

Report paired counts with no significance filter or generalization to
novel keys. Descendants experience different neighborhoods and random
events after divergence. A gain of zero effectively switches off all
intercepts. The list heavily favors weakening the initializer and the
larger redraw rate is extreme. Neither successful reproduction nor a
direct copy establishes sustained adaptation, memory use or survival
through a later shock. No long challenge belongs to this pilot.
