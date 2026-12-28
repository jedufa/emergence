# Does an effective memory delay move with the hazard schedule?

Selected-history CPU challenge at origin 3957669562, copying rule 1.
The preceding [function study](../function/README.md) found that
using a change in energy two or four ticks back was sufficient on
four of five two-phase fields even with intervention deferred to age
six. The corresponding tests at one, three or five ticks failed.
This follow-up asks whether success tracks the period when the
challenge changes. No new origins are sampled.

1. Reproduce the original 57,600-tick history and the three historical
   challenge controls. Keep the fork, risk 384/1024, 14,400-tick
   challenge, maturation, ordinary scoring and fees, and mutation-free
   inheritance. Reuse the same five hazard seeds. Only at the fork,
   choose 2, 3 or 4 interleaved streams per site using the existing
   Habitat implementation. Each phase has its own hazard block every
   eight visits. Switching periods also changes block duration in
   world ticks and which block labels occur. Hazard realizations
   differ even with a shared seed.
2. On each schedule, run the intact population and the earlier
   one-time 31+22 removal across the population, with ordinary
   scoring throughout. Also replay the earlier direct-vote substitutions
   in marked sensitive targets on the unedited genome. Require six
   readings for every lag arm. Supply only the sign of the energy
   change ending 1, 2, 3, 4 or 5 decision ticks earlier. Hold all
   other current scores and the ordinary downstream path fixed.
   Eligibility follows the changing phenotype. This is diagnostic
   access to actual recorded readings, which can exceed a particular
   agent's memory width. No ideal hazard label enters the controller.
3. Primary outcomes are the five final populations and number of fields
   surviving by arm and period. Compare the matched lag to all four
   alternatives. A lag that is an integer multiple of the period also
   samples the same phase, with older information. Keep extinction
   times, realized harvest counts, births and final-state hashes.
   Check the intact private two-tick action readout at every period.
   Its hazard relabeling using tick XOR 1 selects an adjacent tick.
   For odd periods this has no interpretation as a fixed opposite
   phase.
4. Require the exact earlier 35 two-phase outcomes, their state hashes
   and all five two-phase private probe rows. Independently compile
   with the two inherited sets of compiler flags and alternative
   opening mating predicates. Compare raw digests and complete tables.
   The same selected developmental history is shared throughout.
   The experiment tests sensitivity to timing. It cannot establish
   that a new delay would evolve, nor that the measured control is
   optimal for the longer schedules.

## Follow-up after the first field

The first primary build showed extinction for intact and 31+22-cleared
agents in the three- and four-phase challenges on the first field.
The matching observer delays retained 512 agents there. This motivates
a separate diagnosis of what information exists in the actual circuit.

Use the same five fields and three periods. Keep the minimum of six
readings and the marked sensitive target definition. Leave all other
agents and all ordinary hidden updates intact. The direct-vote arms
are as follows.

* Repeat the prior observer intervention for the period's matched lag.
* Supply that change from the observer only if the existing width can
  span both balances (at least period + 1). This is an upper comparison
  on width. It assumes the observation is readable.
* For agents whose existing simultaneous hidden vector encodes the
  change, evaluate an integer combination of those actual hidden
  values and give its sign to the existing motor vote. Eligibility
  and all weights are specified from the genotype before any decisions
  in this challenge or at each birth. Use no new history state. Reverse
  this sign in a separate control.
* Repeat with one existing hidden unit only when its unclipped
  polynomial is a nonzero scalar multiple of the requested difference.
  Select the earliest qualifying row and orient its sign.

Use the ordinary score for every ineligible agent. Both hidden readouts
must be exact before changing the vote. The observer separately checks
the entire integer value against the recorded difference including
any clipping effects, on **every** intervention, even unchanged signs.
A disagreement aborts the run before that vote. Never use a mismatch
to switch an individual to the observer, withhold a vote or alter a
reproduction decision. Archive the initial readers and counts of
eligible decisions. Reproduce the primary matched lag in each period
and require the two-phase full hidden reader to match it exactly.
These readouts are diagnostic changes to scoring. No instruction,
selector, readout or altered weight is added to the inherited genome.

## Follow-up on the sign gate

The first field's exact hidden mixture rescued the three-phase
challenge with 511 agents. No single qualifying row was present at
the fork. The four-phase comparison showed just three eligible
hidden readers there and failed. Test the order of quantization in
the original field at each of the three schedules. Use the same
genotype-specific weights and eligibility in both arms. These
weights are derived exclusively by triangular elimination on the
expressed graph at entry and each birth. No fitting, inheritance
of diagnostic weights, outcome-based selection of readers or
policy updating takes place.

1. Repeat the exact hidden mixture and require identical challenge
   metrics, substitution counts and endpoint hashes.
2. Instead take the sign of each hidden value before mixing, retaining
   the final sign and every other part of the intervention. This tests
   the information removed by quantization for this specified readout.
   The underlying full-value identity must pass before any intervention.
3. For each of these trajectories, tabulate a lower bound on errors
   reconstructing the desired unquantized vote from the hidden signs
   alone, allowing a different arbitrary deterministic function for
   every individual. Also compute the bound when all 16 effective
   native scoring features are available. For each distinct input
   sum the number of occurrences minus the largest output count.
   Compute the corresponding lower bound on deterministic action
   mismatches with all features for decisions with unique winning
   scores. Exclude all score ties from this action comparison. Retain
   the first differing unique-action pair per world, if one exists.
   These are retrospective observer counts. They never enter a choice.
4. Keep the primary analysis on the original seed. Subject to CPU time
   the post-sign intervention can also be repeated on the remaining
   four seeds at each period. Report the scope actually executed.

Before starting the sign-gate runs the available CPU budget allowed
both orders and the private collision audit on all five fields. Retain
the original field as the primary comparison and report the other
four as a separate replication on different hazard fields.

Implementation note after the first original-field raw comparison. To
check the private counts independently and keep the alternate build
efficient, it searches the current age bin with a dynamic list instead
of a tree over the entire lifetime. Native feature 10 is the binned age.
The alternate build verifies monotonicity on every observation and aborts
on a decrease. Both builds retain the full exact input keys and must
produce identical totals, witness pairs and state hashes.
