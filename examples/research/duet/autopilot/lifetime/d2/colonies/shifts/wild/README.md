# The same individual used experience twice in 244 evolving populations

29 December 2026 · [Protocol](PLAN.md) · [Per-pool data](counts.csv) · [Totals](results.json) · [Second replay](replay.json) · [Acquired-state test](../fork/README.md)

**244 of 1,024** unselected populations contained a four-state tracker
that corrected its prediction in both directions during one lifetime.
The threshold in the plan was ten populations. We counted all 115
populations that became extinct. No exact tracker arose in those.
Twelve other populations showed both corrections but ended with no
exact tracker left. A terminal census alone misses those histories.

## A recorded example

Pool 7000005 supplied the first qualifying case by pool number.
Individual 163135 acted on ticks 53,673 through 53,988 inclusive.
The colony clock starts at zero. The case is illustrative, chosen
because it finished both corrections. The example occurs in the
original crowd, under natural reproduction and displacement.

| Rule changed at | First loss | New prediction | Tested on return | Actual action | With old prediction | Immediate gain |
|---:|---:|---|---:|---|---|---:|
| 53,689 | 53,690 | Stay | 53,695 | Gather | Rest | +7 |
| 53,831 | 53,832 | Switch | 53,834 | Rest | Gather | +9 |
| 53,876 | 53,877 | Stay | 53,881 | Gather | Rest | +7 |
| 53,976 | 53,977 | Switch | 53,982 | Gather | Rest | +7 |

At 53,690 it tried scent B, lost ten energy, switched to A and changed
what it expected of a pause. Before the next pause it still preferred
A. Keeping that preference and restoring the old prediction alone
would have made it switch to B at the pause and pass up a good A.
At 53,834 the useful answer was the other way round. Here resting
cost one and an alternative harmful meal would have cost ten.

## Which opportunities counted?

A change qualified only when a cell had gathered in each of the two
preceding blocks and already had the right preference and prediction.
That is a stringent test for evidence available in that actual life.
The first choice is then wrong by construction. The animal receives no
label for that error. A missed meal teaches it nothing. A harmful meal
that it survives supplies the evidence. The test only asks about
the first offer after the following pause, including when a second
unexpected change defeats the update. A new qualifying change and
a pending comparison can coexist.

| Event | Count |
|---|---:|
| All newborns | 195,397,339 |
| Exact tracker newborns in 289 pools | 6,612,146 |
| Exact trackers that acted at least once | 6,559,829 |
| Individuals with an eligible change | 1,851,857 |
| Qualifying change events | 2,683,018 |
| First wrong choice reached | 2,641,294 |
| Surviving harmful meal before next pause | 2,178,800 |
| Following pause reached | 2,019,119 |
| First return reached | 1,987,635 |
| Corrected prediction helped | 1,863,171 |
| Rule changed again and correction hurt | 124,464 |

The immediate comparison added 14,907,079 and lost 996,282 energy
over those repeated decisions. These are local contrasts, with
neither losses to obtain evidence nor whole alternative life histories
in the sum. The advantage on reached probes largely reflects the
1/16 chance of another change, as the mechanism predicts.

Of the exact cells, 1,414,904 succeeded at least once, 340,468 at
least twice in any direction and **297,888** at least once each way.
Of the latter, 212,681 divided on or after completing both, yielding
498,945 births including 3,509 on the completion tick. Long-lived
cells have more chances both to show the behavior and to divide.
This association alone is insufficient to credit birth to learning.
The [fork](../fork/PLAN.md) addresses that issue earlier in a life.
Cells share ancestry. Related births and overlapping episodes are
not independent replicates.

## Verification

The observer has no random draws or output into a cell's decisions.
Only newborns can carry an exact policy because founders have two
reachable states. Every three-row census matched, including every
resident genotype and all recorded events. A second implementation
of the timing of the hidden change matched the census and all counters
byte for byte. An independent Python pass over complete lives checked
41,751 ticks of the first qualifying case in each of 244 pools,
including 619 tested repairs and 592 successes. It reconstructed
private state, energy, actual decisions, blocks of experience and
counterfactual payments. The stored example contains all 316 ticks.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.wild
d=examples/research/duet/autopilot/lifetime/d2/colonies/shifts/wild
python3 -BS -m "$m.generate" originals --jobs 3
python3 -BS -m "$m.analyze" originals --save counts.csv | cmp - "$d/results.json"
cmp counts.csv "$d/counts.csv"
python3 -BS -m "$m.traces" originals alternative --jobs 3 | cmp - "$d/replay.json"
```
