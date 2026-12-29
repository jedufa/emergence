# Six structural matches and two separations

29 December 2026 · [Plan](REDUCED.md) · [Earlier panel](RICHER_RESULTS.md) · [Counts and witnesses](reduced.json)

Nine returning pairings had agreed with a predecessor on 510 binary
histories without matching its expressed equations. Removing irrelevant
rows proved that **six of the nine** give exactly the same private
motor differences as an earlier pairing from a zero start. Two others
differed from **every** earlier candidate on the four inputs
**2, 2, 1, 1**. The registered comparison left one case open.

| Response at entry | Cases | Certified after reduction | Separated | Unresolved |
|---|---:|---:|---:|---:|
| Present | 4 | 4 | 0 | 0 |
| Absent | 5 | 2 | 2 | 1 |

## Why the reduction is exact

Follow nonzero signed links forward from the input. A row outside
this set starts at zero, receives no sensor term and can depend only
on other undriven rows. All remain zero by induction, including rows
with self-feedback. Next follow links backwards from rows with at
least one nonzero motor weight relative to rest. A row outside this
second set cannot affect a motor difference directly or through any
other row. Removing rows outside the intersection preserves every term
needed by the retained equations. Their update order, self-links,
clipping and votes stay the same.

Eight of the 13 earlier candidate comparisons gave identical reduced
equations, covering six events. The [reader](reduced.py) then searched
the remaining five comparisons by increasing length from one to five,
then in lexicographic order over 1, 2, 12, 48, 84, 127, 256, 511 and
1,023. The alphabet and length were chosen after the binary test and
declared before this search. Each history starts at zero. The first
disagreement ended that candidate's search.

In two events both earlier candidates differed on the same input.
It was history 1,630 for each of the four comparisons. The trimmed
equations and a [separate unpruned reader](../../../../../../reversal_review/observer.py)
agreed on all six relative scores for both sides of each witness.
The last comparison exhausted 66,429 histories, for 72,949 tested
across the five comparisons. These are imposed readings. They do
not show that the body experienced this sequence, that a winning
action changed or that either controller gained a benefit.

The [separate exploratory proof](TERMINAL.md) addresses the last case
on strictly positive inputs. It does not change the registered result.

## Reproduce

From the repository root, reuse the [two external archives](../README.md#reproduce).
The commands need no output from any later study.

```sh
m=examples.research.duet.autopilot.lifetime.retention.parentage.assembly.access.window.population
python3 -BS -m unittest "$m.test_reduced"
python3 -BS -m "$m.reduced" --work "$work" --observations "$observations"
```
