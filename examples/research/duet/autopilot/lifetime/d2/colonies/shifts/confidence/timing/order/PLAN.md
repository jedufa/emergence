# Does an older outcome matter when the pause stays put?

Follow-up to [placement](../PLACEMENT.md). The first cohort's aggregate
GGL result, 162 versus 12 of 512 uniform draws, motivated the question.
The case designer has seen those totals and evaluated synthetic histories.
The design below precedes inspection of individual draws and all repeat
outcomes. Neither a positive nor a negative result changes the earlier
registered endpoint.

## Primary pair

Use the original uniform draw per assigned pool and arm, without
resampling. Compare **L–GGL** with **G–LGL**. All four signed offers
are one food. G pays 9, L costs 10. The common dash stands for one to
five empty ticks costing one each. Start both copies at energy 64 and
row zero. Require every gather to be voluntary and every blank to be
declined. The copies have the same age, energy, cue sequence, actions,
outcome counts, last gain and recent loss. Only the order of the first
two payments differs. No change of self, gap position, blank length,
current condition or readout cue is allowed within a pair.

Immediately before the final loss, require both to prefer that food
exclusively. On separate copies replace the final loss with a gain.
Both must still prefer it. On the loss copies probe which food would
be gathered next, without advancing for either readout. Test both
food labels. Each pass requires one fixed food for all five delays.
Never substitute a forced action for an unavailable history.

An outside observer starts at one half and switches its hidden sign
with probability 5/128 only on intervals without pauses in Between,
or 5/32 only after a pause in After. Update odds by 7 or 1/7 on meals,
by one on a signed refusal. Include the next hazard and payment error
of 1/8 in the readout, with no new pause. The cell sees none of these
probabilities. The predicted next payment after the common loss in
After is 0.6433 versus 0.3567. Score keep then switch as the target
pattern. In Between both are 0.4579. Count the same pattern for
specificity and record both switching separately. Do not call a split
calibrated in Between for this pair.

Report the complete denominator, living draws, voluntary opportunities,
common pre-loss preference, common gain control, distinct pre-loss
states, target and opposite responses, and both keeping or both
switching. Count the target pattern's overlap with GGL placement.
Use each cell at most once per endpoint. On a success check that
exchanging only the pre-loss state between the two replay copies
exchanges the response to that loss. This is a deterministic check
of the state that controls the decision.

## Bounded secondary search

Search both food labels for a common signed sequence with the following
form. First gather the target food m times, m from 2 through 5. End with
the same two immediate target gathers, a gain then a loss. Between the
earlier gathers, optionally insert a single run of one through four
refusals of the opposite food after gather i, where 1 ≤ i < m. Allow
at most ten signed offers including the final two. Permit either no pause
or one pause after any of the first m gathers. If a pause and the
refusals share a position, place the pause first. The positions of all
events are identical across each pair. A pause must work at all five
lengths for the same food and same histories. Count no-pause and
with-pause results separately.

Enumerate every pair of different G/L strings of length m with equal
gain counts. Recompute the observer probabilities for each history
under the actual test ecology. Require both next-payment probabilities
above 0.53 before the loss and again on the gain-control branch. After
the loss one must exceed 0.53 while the other falls below 0.47. Put the
high history first. Keep only such pairs as candidate opportunities.
Require the same voluntary, selective and reward checks as in the
primary pair. Score keep then switch and its reverse separately.
Count opportunities even if no state or choice separates. Preserve
one passing witness per category and uniform draw, in order of fewest
signed offers, fewest target gathers, earliest refusal position,
earliest pause position, alphabetical high and low meal strings, then A
before B. Zero denotes absence. Empty assignments stay in all primary
denominators.

This is a finite existence search for individual examples. Report
descriptively by arm and cohort, including within the GGL-positive draws.
The candidate sets differ across ecologies, so comparison of raw
secondary counts alone cannot demonstrate evolutionary enrichment.
An absence does not rule out a different learned computation, more
complex cue sequences, or a longer memory.

## Designed controls

On isolated copies only, use an eight-row table constructed to pass
both GGL placement and the primary pair in After. Change a single
transition in that copy, from row 3 on an A loss, destination 6 to 4.
Require the timing response to remain and the primary order split to
disappear. Include the food-mirrored table. These are positive and
negative instrument controls, never inserted into evolving populations.
