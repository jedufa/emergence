# Removing positions touched by shared keys leaves the direction open

[Interim result](README.md) · [Key overlap](../../EXPANSION.md) · [Earlier check](../../RESULTS.md)

The [lead of 3 to 69](README.md) applies to 8,154 positions outside the
pilot. Remove the 131 positions touched by any key appearing in both
the development and challenge schedules. For the remaining 8,023 the
same ten-condition survival counts permit **83 more fresh wins or 117
more copy wins** at the extremes. This retrospective calculation tests
what the anonymous totals determine. The actual outcomes at the removed
positions are unknown. Sharing a key does not establish a bias.

## How to reach both extremes

Match keys over the whole schedule before cutting it into groups.
Sixty-six keys occur in both roles. Count a position touched in both
roles once. None is in the pilot. At most 83 consistent fresh wins and
117 consistent copy wins are possible before deletion. Removing
positions cannot increase either count. The following tables, already
certified in the earlier and [interim proofs](proof.json), show that
the two bounds on the signed difference are sharp. Each pair of counts
is in copy, fresh order.

| Group of positions | Touched | Table maximizing fresh | Table maximizing copy |
|---|---:|---:|---:|
| 38–791 | 12 | 12, 4 | 12, 4 |
| 792–2,047 | 21 | 13, 16 | 15, 13 |
| 2,048–5,119 | 50 | 39, 33 | 44, 27 |
| 5,120–8,191 | 48 | 36, 30 | 46, 26 |

In the first scenario every copy win fits in a touched position of its
own group. Fill unused touched positions with outcomes that failed all
ten conditions. All 83 fresh wins remain. In the other scenario all fresh
wins fit, leaving 117 copy wins. Each construction uses one joint table
for the last two groups. No survival count or pair intersection changes
before deletion.

This calculation permits arbitrary placement of patterns within each
group, subject only to those survival counts. It does not impose
individual histories, entry times or a model of dependence. These
are compatible anonymous tables. They cannot establish that the engine
would realize either assignment, that deletion changes the sign, or that
the remaining histories are independent.

## A separate result survives deletion

Consider ordinary copy survivors who also survived a given change.
Full withdrawal of marked placements retained 14, 17, 47 and 53 across
these four groups. Subtract each group's touched count, flooring at
zero. At least **2 + 0 + 0 + 5 = 7** retained successes remain,
improving the [previous lower bound of four](../../RESULTS.md).
The corresponding lower bounds for row-three withdrawal and exchange
remain 19 and 17. These are three separate comparisons. They impose no
failure requirement on fresh growth and do not require the same
successes in all three.

## Check

The [verifier](sensitivity.py) checks the stored upper bounds and
examples against the public projections, recounts both directions from
each example, and verifies deletion capacity separately in each group.

```sh
p=examples.research.duet.experience.erg_memory.transfer.partial
python3 -BS -m "$p.sensitivity"
python3 -BS -m unittest "$p.test_sensitivity"
```
