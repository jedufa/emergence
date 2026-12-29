# A third population survived without the original subtraction circuit

[Study](../../residual.md) · [Investigator and blind order](audit.json) · [All 88 trials](readouts.csv) · [Second build](alt-receipt.json)

At 32 ticks per quality step, a latest-reading survival detector missed
one of 15 intact entrants at the 8,192-tick endpoint. We inspected that
case and the first other founder in a fixed blind order. The latter was
a known survivor at eight ticks. The detector was a way to find an
exception, with no demonstrated forecasting skill.

Only the map shifted by 16 columns sustained 1140564972. The other
three placements failed in every condition. The comparison founder
1150340351 lost all 44 copies. The table gives the full 14,400-tick
outcome on the exceptional map. These were independent forks from
one entry state, with continued reproduction and frozen mutation.

| Private contribution at scoring | Outcome | Score vectors changed |
| --- | ---: | ---: |
| Intact | 469 alive | 0 |
| Direct directional subtractions silenced | 469 alive | 0 |
| Last reading | Extinct by tick 1,521 | 36,174 |
| Last two | Extinct by tick 911 | 41,539 |
| Last three | Extinct by tick 1,992 | 40,639 |
| Last six | 245 alive | 1,872,583 |
| Constant energy, true age | Extinct by tick 1,346 | 31,436 |
| Exclude negative intake at last update | Extinct by tick 1,277 | 107 |
| Exclude positive intake at last update | Extinct by tick 2,037 | 323 |
| Exclude both signs | Extinct by tick 1,897 | 821 |
| Zero private output | Extinct by tick 1,295 | 71,691 |

The last-six copy took a different first action at the first tick.
An intact and a reconstructed solution can both persist on distinct
paths. Removing the direct comparator had no exposure, while suppressing
the whole private output did. Removing gains and losses separately
first changed an action at offsets zero and 46 respectively. This is
suggestive in one selected placement. A difference between three and
six readings could also reflect initialization, parity or selection.
The [next test](../../alternation.md) isolates negative self-feedback
and earlier individual observations.
