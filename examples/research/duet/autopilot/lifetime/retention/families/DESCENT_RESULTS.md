# Were carriers more likely to become parents within 1,024 births?

Yes in [the planned comparison](DESCENT.md), but **the direction
depended on how we defined comparable births**. There is no reliable
evidence that the delayed choice helped anyone reproduce.

A carrier could reproduce both the factual and altered action paths
of the 83-update [example](README.md) on its fixed inputs. We tested
all possible donations from each of the recorded parental pairings.
A carrier did not necessarily experience those inputs in its own life.

We kept all 42,722 births with 1,024 further recorded population
births available. That excludes the focal survivor. In 42,434 births
no donation could express the response. In 13, all four could.
The remaining 275 births allowed both outcomes. Of these, 91 received
a matching controller and 184 did not.

## What the actual descendants show

| Comparison | Matched strata | Carriers becoming parents | Other births becoming parents | Weighted control rate | Difference in points |
| --- | ---: | ---: | ---: | ---: | ---: |
| Same parental controllers and child width | 11 | 23 / 48 | 22 / 57 | 35.76% | +12.15 |
| Same parental controllers | 16 | 39 / 87 | 73 / 172 | 43.74% | +1.08 |
| Same two actual parents | 44 | 29 / 68 | 39 / 89 | 45.13% | −2.49 |
| All mixed opportunities | 1 | 41 / 91 | 80 / 184 | 43.48% | +1.58 |

Each control rate weights a stratum by its number of carriers.
The raw control fractions and the weighted rates therefore differ.
The primary comparison left 43 carriers and 127 other individuals
without a match. Their outcomes still appear in the [records](births.csv).
The endpoint was whether either parental position was occupied at
least once in the next 1,024 population births. Both positions count
equally. No one was removed for failing to reproduce.

The primary prediction passed. The difference was +4.56 points
by 256 further births, +12.85 by 512, and +12.15 by 1,024. Dropping
each primary stratum in turn left the last difference between +2.78
and +17.03 points. With the same two actual parents, the analogous
range was −5.59 to +2.02. The pools differ in both membership and
controls. These are sensitivity checks, not confidence intervals.

The 48 primary carriers had 95 children, 24 carrying the response,
and 103 grandchildren summed over those carriers. The 57 other
births had 92 children, 14 carrying the response, and 75 grandchildren.
At matched weights, the carrier averages were 1.98 children versus
1.50 and 2.15 grandchildren versus 1.27. Distinct grandchildren
are counted once for each focal grandparent, even if related through
both parents. Focal families and windows can overlap.

The archive lacks a tick for each birth. We cannot tell whether
choice 87 occurred before reproduction, or even whether a carrier
reached that age. Parent identity, other inherited traits and the
conditions experienced in a lifetime remain important. This result
cannot identify the consequence of the delayed response itself.

[Exact fractions and sensitivity](descent.json) include zero-outcome
counts and every omission. For the primary comparison the number of
nonparents was 25 among carriers and 35 among other births. Verify
the tables by direct pedigree traversal and a second chronological
count from the repository root.

```sh
python3 -BS -m unittest examples.research.duet.autopilot.lifetime.retention.families.test_descent
```

## Same parents and same width

A [post hoc comparison](SIBLINGS.md) requiring both the same two
actual parents and the same child width retained just **22 of 91**
eligible carriers, with 28 noncarrier siblings in 16 groups. Ten of 22
carriers and 11 of 28 siblings reproduced within the next 1,024 births.
The weighted control rate was 37.88% and the carrier rate 45.45%,
a difference of +7.58 points. The analogous differences after 256
and 512 births were +2.27 and +13.64 points. Omitting each group in
turn gave +3.17 to +18.33 at the last horizon.

How much changed because different carriers entered the comparison?
Hold the original comparison groups intact and restrict only the
carriers to those 22. Then replace the controls with siblings of
equal width. All entries are differences in percentage points.

| Starting comparison | Original difference | Same 22 carriers with original controls | Same 22 with equal-width sibling controls |
| --- | ---: | ---: | ---: |
| Parental controllers and child width | +12.15 | +1.10 | +7.58 |
| Actual parents | −2.49 | 0.00 | +7.58 |

Most of the original gap between the two comparisons disappears when
using the same carriers. The remaining positive figure depends on
which siblings enter the control pool. The sample is small, selected
and related. No tick or actual choice sequence is established by
this comparison.

[Exact decomposition](siblings.json) is reproducible with
`python3 -BS -m examples.research.duet.autopilot.lifetime.retention.families.siblings`.
