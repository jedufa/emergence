# Who gets the next vacancy?

In the [allocation panel](../gate/PLAN.md), an early window at limit
384 had 73,320 unique winning proposals and 4,314 births. This is a
reason to test the admission rule at the original 512. We saw that
window and the file format. We have not compared allocation arms.
This follow-up **shares the 40 origins and two baseline histories per
origin** with the allocation panel. It is not a new replication of
the threshold effect.

## The intervention

On each mild tick leave the entire choice of action, death, resting
partner selection, choice of site, site contest, parents' payment of
15 each and the count of available places unchanged. Use four
cardinal neighbors, 512 physical places and either 40 or 60 for the
entire 57,600. Adjudicate a shortage of places among the unique site
winners by one of three rules.

* Native selects the lowest leader IDs. The leader of a pair is the
  parent with the smaller ID. After founders, smaller IDs mean earlier
  birth or earlier admission on the same tick.
* Lottery selects the smallest independent deterministic pseudorandom
  ranks keyed by seed, absolute tick and leader ID in a separate
  counter namespace. Break ties in favor of the smaller ID.
* Reverse selects the highest leader IDs.

Do not change any selection if they all fit. Commit all selected
births in the usual **ascending** ID order, preserving slot assignment,
child IDs and mutation draws when the accepted set is the same.
At 57,600 switch all groups to native admission, minimum 60 and risk
384 per 1,024 as in the main panel. Include both intact and two-value
continuations and keep all endpoints. This leaves ID priority in other
parts of the engine intact.

## Tests

Within each seed average across both thresholds. For lottery minus
native and reverse minus native, predict that passing places to more
recently born parents lowers mean leader age and increases the fraction
of newborns who themselves breed before the challenge. Test survival
and the late signed response in both directions. These four outcomes
for each rule give eight paired tests. Add two interactions, each
intervention's 60-minus-40 contrast minus the same contrast under
native admission, for survival only. Use two-sided exact sign tests
of nonzero seed differences with factor ten. For a directional claim
require the prediction and adjusted p below 0.05. For a preparedness
claim require response and survival to pass in the same direction.
For every comparison publish means, signs and ties. No post-selection
of seeds. Report kin categories, food, crowding and losses descriptively.

For age record actual age at the decision for accepted leaders.
The baseline panel does not log age. Recreate it for native on each
new trajectory **on that same pre-birth state** as an immediate control
for age, rather than replay the baseline. Thus test the two age
predictions on each intervention's own states. Do not compare the
age observed under one history with an imputed age in a different
history. Count vacancies with excess demand, delivered births and
the share of admissions that would be replaced by native priority.
Require agreement between sampled reference enumerations and actual
decisions **including exact couple, order and site**, plus the
original setting's two control tapes. Require that every switch of
parent set preserves the instantaneous number of births. Any change
in total births arises later in the trajectory.

The key question is whether an engineered tie-breaker selects for a
specific kind of population. The experiment can test its importance
under these conditions. It cannot remove other sources of ID bias or
establish an optimal rule.
