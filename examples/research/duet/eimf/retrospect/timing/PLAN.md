# When does a newly evolved tracker have a chance to persist?

Frozen exploratory design, 29 December 2026. Historical aggregate results and
the displaced birth in 7000984 are already known. The independent recipient
interventions below have not yet been inspected. This is a new use of old
populations, with no confirmatory significance threshold or evidence grade.
Use the [four-row rules](../d2/README.md) at the source revision named there.

## Assignment before looking at outcomes

- Primary panel of 512 pairs. Pair each donor from 7000512 through 7001023
  with recipient donor minus 512. Repeat on 256 pairs using donors 6000256
  through 6000511 with recipient donor minus 256. Keep panels separate.
  The two halves of each panel never exchange roles. Never choose a case
  for terminal survival, historical loss, size of benefit or its sign.
- Replay every assigned pair in the slow-change, four-row arm. Match all
  three archived snapshots per population by their pinned digest, including
  extinct cases. Stop the panel on a mismatch. Keep missing opportunities
  in assignment counts and separate from an observed zero effect.
- Select the first child proposal whose action rule, from the newborn start,
  exactly matches any of the four tracker starts and whose parent does not.
  Include a child displaced before its first decision. Count any living
  descendants (kin) separately from a continuous family in which every link
  still implements a tracker. A mutation can destroy a rule without killing
  all relatives. Report elapsed time and censor a historical 512-tick
  outcome if the cutoff comes too soon. The natural cutoff is tick 65,536.

## Primary contrast

Introduce the selected child into the paired **independently evolved**
recipient at ticks 4,096, 16,384 and 65,536 after all placements. Use
the child's actual destination slot at all three times. Replace its occupant,
if any. Use the same newborn body, including energy, sign, regime and initial
state. Only its decision table varies. Skip introductions into extinct
recipients. The post-introduction clock starts at the next tick.

The endpoint is at least one family member, including the entrant, alive
512 ticks after introduction, regardless of later mutations. For each
origin pair and time, take the mean of 32 paired indicator differences,
edited child minus a copy of the immediate parent's table. The primary
quantity is the early difference minus the late difference, averaged equally
over pairs with a gain and both recipients available. The expectation is
a larger advantage early, when the background has had fewer opportunities
to adapt. A nonpositive estimate runs against this prediction. Also report
paired early and late levels, the middle time, raw help and harm counts,
and the standard error across origin pairs. Do not treat 32 continuations,
three times or multiple offspring as independent origins. Repeat the main
contrast without the previously studied donor 7000984.

## Controls and secondary contrasts

1. Compare a one-bit silent edit of the parent. Flip the low bit of the
   first positive-outcome transition for a refusal or a blank. Positive
   feedback is impossible at that field. Verify the same birth action graph.
   Later mutation may expose that field. Monitor this control separately.
2. Run the unmodified recipient and an introduction immediately undone
   before its next decision. Require exact agreement of final population,
   marked line and random streams. This checks the intervention machinery.
   An absent entrant in the unchanged world supplies no family denominator.
3. At the donor's actual birth, retain the recorded placement and also replay
   one different legal destination for the newborn. Consume the same space
   draw, substituting a distinct index from the same free list or full pool
   with a separate random stream. Advance the remaining proposals in order.
   If a single free slot is available there is no placement comparison.
   A later proposal can overwrite the entrant in either arm. A same-tick
   loss has zero family presence in every continuation of that placement.
   Compare edit and parent-copy within each placement on fresh futures.
   Report the difference between placements for the edited child. This
   intervention can displace a different individual. It does not isolate a
   pure property of the location. Keep original outcomes, alternative
   placement, new futures and unrelated recipient introductions distinct.
4. Describe historical loss cases separately, including losses on the birth
   tick, and check if a greater family presence remains possible under other
   futures or placements. These selected contrasts inform mechanisms only.

Use deterministic disjoint streams keyed by donor, replicate and process.
Restart the same future streams across matched arms and times. Once population
histories diverge the same draw can serve different individuals. Keep the
original physics, competing families, ongoing mutation and overwrite rules.
No diagnostic affects a reference world. Report both the evidence for a
specific mechanism and the limits of generalizing to other worlds.
