# What happened after opposite harvests?

**The four subjects with archived decision traces had consequential
experiences. None had a path from energy through a private row to unequal
action weights.** Private values sometimes diverged. The private
contribution to the seven scores stayed identical across the two copies.
The [historical CPU pilot](../autopilot/lifetime/ecology/README.md)
provides a way to observe this distinction in living controllers.

## What did the copies experience?

The [stock comparison](../autopilot/lifetime/ecology/SUPPLY.md) repeated
the same four selected subjects under five supplies, six arms and both
initial mappings. The 240 copies made 11,512 live decisions in 16,800
scheduled slots, including terminal actions and repeated controls.
The reversal arm alone accounted for the following counts.

| Observation | Count |
|---|---:|
| Scheduled decisions | 2,800 |
| Decisions reached alive | 1,886 |
| Gathered | 777 |
| Positive harvest followed by surviving update | 381 |
| Negative harvest followed by surviving update | 378 |
| Harvest followed by another observed choice | 757 |

For each subject and stock, pair the two reversal copies at the same
absolute tick. They see the same scent under opposite payoff mappings.
An offer becomes realized feedback only after the subject gathers.
The recurrence updates only if the individual survives. A terminal
harvest contributes to intake but cannot affect a later choice.

| Paired observation | Count |
|---|---:|
| Both reached the decision | 842 |
| Both gathered and received opposite intake | 318 |
| Both survived that intake | 308 |
| Both had a next recorded decision after that intake | 307 |
| Any later decision after at least one such surviving pair of harvests | 469 |
| Of those later decisions, identical effective policy vectors | 109 |
| Also identical on recorded physical fields | 103 |

The first four rows count immediate opportunities. The last three
count each subsequent pair once, even when several earlier harvests
qualify. Fifteen of 20 subject and stock combinations had an opposing
update. Fourteen contributed at least one physical match. The full
match requires the same UID, tick, age, scent, site, prepayment energy,
health, stock, terrain, upkeep and raw features. The effective input
uses the native correction for the prepayment energy bin. All 103
matches agreed on private values, scores and actions. Matching on
post-exposure physiology and survival can remove real effects.
Unrecorded world state may differ.

## What accounts for different decisions?

Across all 469 later pairs, 82 had different private values, zero had
different private score contributions and 18 had different winners.
Only one of the four controllers had an energy-driven row. It could
not alter a score difference through that row.

For each of those 18 splits, exchange only the current energy feature
and recalculate both winners. This exchanges the actions in five cases.
Separately, exchange all other current policy features as a group. This
exchanges the actions in the other 13 cases. For example, UID 169280
at tick 57,611 with abundant stock had effective energy bins −4 and
−2. The two copies chose gather and move north. Swapping the bins
exchanges their choices. The calculation holds each copy's other
inputs and private state fixed. It cannot say which earlier events
produced the differences or what the next state would have been.

Repeating the exchange one [native feature](../../../../engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu#L550-L568)
at a time gives the following breakdown. Some combinations of
interchanged features may be physically impossible.

| Input sufficient by itself to exchange both winners | Splits |
|---|---:|
| Current energy bin, feature 1 | 5 |
| Local jungle value, feature 5 | 2 |
| Stock minus impact and eight times terrain, feature 15 | 7 |
| No single input sufficed | 4 |

The historical reversal offered only the two extreme scent values.
The neutral arm masked scent. For every live choice including controls,
the reader scores all three scents separately at that frozen state.
The [private threshold bound](THRESHOLD.md) excludes a middle exchange
with both anchors retained at all 11,512 contexts. The four slopes are
+1, −3, −2 and 0, so the spacing exclusion already suffices. These
are counterfactual choices. The historical pilot did not administer
the three-scent task.

## What if more contexts had been observed in the larger panel?

The [separate entry archive](../autopilot/lifetime/needs/README.md)
has 126 entrants at tick 57,600 from 512 assigned origins, with 384
lost before the draw and two entry losses. The reader has entry
states for these subjects and no comparable series of subsequent
decisions. It can still bound **all later matched presents** under
the unmodified [private recurrence](../autopilot/lifetime/ecology/run.py).

Let w be the gather minus rest slope for scent. The two middle score
contrasts must differ while both lie in the half-open interval
(−16 |w|, 16 |w|]. Rest wins ties. Hence a change of **strictly less
than** 32 |w| is necessary. For each controller the reader enumerates
private contrast offsets under relaxed choices of row signs. Each
offset is the sum of each sign times its gather minus rest motor
weight. A singleton set cannot change the middle winner. Otherwise
its smallest gap lower-bounds the change between distinct offsets
at any identical present.

| First sufficient exclusion | Entrants |
|---|---:|
| Width at most 96, the private score increment | 117 |
| Only one relative offset even with relaxed signs | 5 |
| Distinct offsets too far apart given the motor weights | 2 |
| Invariant sign under every surviving update | 2 |

A row initially zero with no sensory drive and only zero upstream
contributions remains zero, even with a self-link. All other rows are
first allowed any sign independently. The final tightening uses the
positive resulting energy on every surviving step. When a row starts
with the nonzero sign of its sensory weight, has no incoming links
from other rows and has nonnegative self-feedback, its sign persists
under addition and clipping. This fixes the relative offsets for the
two remaining seeds 1781265046 and 1781894332.

This conclusion assumes the archived entry state, uninterrupted
updates, fixed weights, gain 96, sign readout, identical current
inputs between histories and cues −16, 0, +16. It leaves open effects
mediated by changes in current physiology, environmental memory, other
tasks and altered controllers. Neither panel establishes lifetime
learning or its absence.

## Inspect the reduction

From the repository root, run the standard-library reader.

```sh
python3 -BS -m examples.research.duet.eimf realized
```

Use `--json` to inspect the `payload`. It includes per-copy counts in
`branches`, the 20 comparisons in `pairs` including update and match
ticks and all `action_splits` interventions, and the 126 private bounds
in `panel.subjects`. A null
minimum step denotes one possible offset. The reader checks input
digests and the upstream receipt audits, reconstructs the factual
winner and rejects divergent schedules or incomplete coverage. It
starts no simulation and writes no branch state.
