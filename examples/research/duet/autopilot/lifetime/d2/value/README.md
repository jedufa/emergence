# The original state did not confer a consistent decision advantage

[Plan](PLAN.md) · [A0 crossings](../native/README.md) ·
[All counts and cluster totals](results.json) · [Earlier reset test](../../benefit/README.md)

The archived controllers sometimes act on private state. But on
the offered scents, their own state gave just **five more correct
choices in 58,380 directed comparisons** than using the history
from the opposite mapping at that tick. The same difference of five
appeared under a steady mapping. Only eleven exposed individuals had
a changed choice on the switching treatment. Five had a positive
net difference, five a negative one and one broke even.

## Accounting

A hit is gather on good or rest on bad. Compare both directions of
each pair while keeping the recipient's current inputs. Better,
worse and neither concern changed winners only. In the last column
compare energy only where both actions are rest or gather. Include
the unit activity charge. No unobserved movement expense is assumed.

| Treatment | Comparisons | Changed | Better | Worse | Neither | Binary changes | Energy on binary subset |
|---|---:|---:|---:|---:|---:|---:|---:|
| Switched | 58,380 | 337 | 107 | 102 | 128 | 92 | +4 |
| Steady | 56,012 | 314 | 108 | 103 | 103 | 95 | −6 |
| Scrambled | 59,850 | 308 | 100 | 101 | 107 | 113 | +39 |
| Switched, equal features | 26,994 | 20 | 4 | 7 | 9 | 2 | −14 |
| Switched, strict field match | 26,888 | 18 | 4 | 6 | 8 | 2 | −14 |

The last two rows are nested subsets. The 18 changes represent
**nine paired ticks** across six individuals, with no tied winner.
Matching requires equal effective inputs, measured features, raw
energy, health, site, stock and upkeep. Other aspects of the prior
histories may differ. The two changed binary choices come from
one paired opportunity. The same measure on the strict scrambled
subset yields +14. Neither sign is evidence of a stable skill.

## Reversals and context

In each changed phase take its first 16 scheduled opportunities
and keep only choices reached by both copies. Below are intact hits
minus the substituted hits. Positive means the original state led to
more correct actions. The windows are repeated observations from
historical assignments, without an independent holdout.

| Stock | First window | Second window | Entire record |
|---|---:|---:|---:|
| 8 | +2 | −1 | +2 |
| 16 | +2 | −2 | −6 |
| 32 | +5 | +3 | +15 |
| 64 | −3 | −2 | −8 |
| Abundant | 0 | −5 | +2 |
| All | +6 | −7 | +5 |

Stock 32 has the most encouraging direction and was already known
from the reset comparison. It is not a new replication. At this
stock the strict field subset contributes zero advantage in both
windows and −1 over the record. The original reset test estimates
the effect of changing state **and allowing future outcomes to
unfold**. This question changes one decision in a copy only, with
no further rollout. Reused histories and available denominators
differ. A net difference in current hits cannot establish a change
in survival, or the absence of another kind of useful memory.

From the repository root run
`python3 -BS -m examples.research.duet.autopilot.lifetime.d2.value.run`
to check conservation, nesting and A0 denominators. Add `--work`
and the [private living directory](../../living/METHODS.md#reproduction)
to match both original trace sets and recompute every comparison.
No individual trajectory or private storage reference is published.
