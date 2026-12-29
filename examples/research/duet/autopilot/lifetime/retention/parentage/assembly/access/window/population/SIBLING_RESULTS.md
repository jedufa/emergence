# Siblings with a new motor pattern averaged 0.026 fewer children

**The [positive prediction](SIBLINGS.md) failed.** In this selected
population the matched means were 1.9834 versus 2.0094 children over
512 ticks. The difference was small and changed sign when each family
had equal weight. Birth order also mattered to the comparison.

A new pattern means that none of the 512 individuals alive at entry
had the same six rest-relative motor scores on all 16 four-reading
inputs. Each string of 12 or 84 starts from zero private state. We
use gain 96 and compare the scores after the fourth update. There were 443 distinct [entry patterns](../../../../../../transmission/README.md).
We assigned this label at birth, regardless of earlier births, later
returns or survival. A score pattern can differ without changing any
actual action.

## Which siblings could be compared?

We counted all four labelled strand donations at each observed parental
contact, even when two options gave identical sequences. The table shows
actual births by their number of options yielding a new pattern.

| Options out of four | Entry pattern | New pattern |
|---:|---:|---:|
| 0 | 2,596 | 0 |
| 1 | 113 | 35 |
| 2 | 2,021 | 2,071 |
| 3 | 923 | 2,749 |
| 4 | 0 | 33,238 |
| All | 5,653 | 38,093 |

The 1,582 births after tick 71,488 included 314 entry and 1,268 new
patterns. We excluded them from all offspring comparisons because the
record ended at 72,000. The remaining 42,164 included 5,339 entry and
36,825 new patterns. Of those, 2,909 and 4,643 respectively had at
least one option of each kind. An available alternative alone did not
supply a sibling control.

We required the same two physical parents in either order and the same
decoded controller width. In 986 families we found 1,809 new-pattern and
1,522 entry-pattern siblings meeting both conditions. They represented
131 new and 63 entry patterns. Each new-pattern sibling contributes its
own outcome minus the average among entry-pattern siblings in its group.

## Outcomes over equal time

For birth boundary b, we counted distinct children in either parental
position after b through b plus the indicated number of ticks. We kept
all early deaths and zero outcomes. The same 3,331 siblings contribute
to every row. Totals are raw. The comparison weights the entry group
to give each new-pattern sibling one vote.

| Measure | Ticks | New total | Entry total | New mean | Weighted entry mean | Difference |
|---|---:|---:|---:|---:|---:|---:|
| Children | 128 | 1,729 | 1,505 | 0.9558 | 0.9442 | +0.0115 |
| Children | 256 | 2,617 | 2,224 | 1.4467 | 1.4402 | +0.0065 |
| Children | 512 | 3,588 | 2,999 | 1.9834 | 2.0094 | −0.0259 |
| Ever a parent | 512 | 938 | 784 | 51.85% | 51.96% | −0.11 points |
| Alive | 128 | 569 | 461 | 31.45% | 31.15% | +0.30 points |
| Alive | 256 | 482 | 382 | 26.64% | 26.07% | +0.57 points |

The exact primary difference was −4,927/189,945. There were 429
positive, 409 negative and 148 tied groups. Giving each family one
vote instead yielded **+0.0200**. All 986 matched families happened
to have just one matched width.

## How sensitive was the comparison?

| Restriction | Families | New siblings | Entry siblings | Difference in children |
|---|---:|---:|---:|---:|
| Same width | 986 | 1,809 | 1,522 | −0.0259 |
| Any width | 1,169 | 2,276 | 1,810 | −0.0896 |
| Same width, both sequence pairs absent at entry | 266 | 480 | 398 | −0.1774 |

Every new motor pattern required an unordered pair of sequences absent
at entry. The reverse need not hold. The last row kept the 36,825
eligible new-pattern births and only 1,200 of the 5,339 entry-pattern
births before matching again. Both sensitivity tests change which
individuals contribute.

Omitting one physical family across widths left 1,799–1,808 new and
1,515–1,521 entry siblings. The difference ranged from −0.0409 to
+0.0056, positive in one of 986 omissions. Omitting each of the 131
matched new patterns in turn left 728–986 groups with 1,342–1,808 new
and 1,124–1,522 entry siblings. The range was −0.0698 to +0.0355,
positive twice. These are sensitivity ranges.

Among every pair of discordant siblings at equal width, the new-pattern
sibling came first in 1,483 comparisons and later in 1,407, with no
simultaneous births. The weighted differences in children were **+0.238**
when born first and **−0.300** when born later. Each pair gets weight
one divided by the number of entry-pattern controls in its group, so
summing the two weighted contributions recovers the primary result.
Siblings can appear in multiple pairs.

These comparisons describe one related population. Family size, birth
order, other inherited traits and local conditions could all influence
the differences. The results cannot establish a causal effect of a motor
pattern, a change in general fitness or selection for novelty.

## Reproduction

The [aggregate receipt](siblings.json) records exact fractions, zeros,
coverage and signs. Two calculations of the short panel agree on all
labelled options. We counted direct offspring through donor edges and
separately in chronological order from the second native birth log.
The birth clock matches the earlier [activation](../../../../../activation/README.md)
digest. Both parent identities, survival at reproduction and the
512-tick lifespan bound were checked against the membership intervals.

From the repository root, use the existing private directories from the
[verified membership census](../README.md). The first command below
requires only public files. The second verifies the receipt byte for
byte without running a world. Set `work` to the private witness
directory including both assembly logs and `observations` to the private
membership directory.

```sh
m=examples.research.duet.autopilot.lifetime.retention.parentage.assembly.access.window.population
python3 -BS -m unittest "$m.test_siblings"
python3 -BS -m "$m.siblings" --work "$work" --observations "$observations"
```
