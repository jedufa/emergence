# All 42 returns through new pairings matched on longer inputs

29 December 2026 · [Plan](RICHER.md) · [Population census](PLAN.md) · [Counts](richer.json)

After a response disappeared, it sometimes came back in a pairing of
strands absent from its entire recorded history. **All 42 such returns
matched an earlier pairing on every one of 510 input histories.** We
predicted at least one match and at least one separation. Only the
first prediction passed.

| Response at entry | Return events | Same sequence pair seen earlier | New pair with equal coefficients | New pair with only a panel match | No panel match |
|---|---:|---:|---:|---:|---:|
| Present | 97 | 74 | 19 | 4 | 0 |
| Absent | 493 | 474 | 14 | 5 | 0 |
| Total | 590 | 548 | 33 | 9 | 0 |

The 590 events involved 593 newborns. Each event had one distinct
returning pairing, so none mixed familiar and new pairings. Entry is
the first recorded boundary for these comparisons. A pairing could
have occurred before that boundary. These events all belong to one
selected population.

## What was the same?

A match requires all six private motor score differences from rest
to agree after every string of one to eight readings drawn from 12
and 84. Each starts from zero. The [reader](richer.py) evaluates
351 distinct pairings, checking the 16 four-reading histories against
the original transmission panel. Return times remain fixed by that
earlier panel.

For 33 of the 42 returns, at least one earlier pairing had the same
signed sensor and recurrent coefficients and the same motor weights
relative to rest. Missing rows were padded with zeros. Starting from
the same state, the two updates therefore sum the same terms and
clip to the same values. By induction the relative votes agree for
any common input history. The nine remaining panel matches lack this
certificate. Different coefficients alone do not prove the outputs
can differ. The [next test](REDUCED.md) addresses these nine.

Each returning pair was checked against every distinct pair that had
supplied the same short response strictly earlier, including entry
and intervening births. Simultaneous newborns were grouped before
updating that history. Across 706 comparisons, 548 matched the exact
pairing, 128 matched the coefficients with a different pairing and 29
further comparisons agreed on all 510 histories. One comparison first
differed after five readings. In that event the returning pairing
itself had appeared before. All 55 comparisons involving the 42 new
arrivals agreed on every history.

The panel examines only private scores. It has no ordinary body
inputs or action test. Matching scores here cannot establish the same
lifetime behavior, learned rule or reproductive benefit.

## Reproduce

From the repository root, reuse the two [verified external archives](../README.md#reproduce).
The commands start no new worlds.

```sh
m=examples.research.duet.autopilot.lifetime.retention.parentage.assembly.access.window.population
python3 -BS -m unittest "$m.test_richer"
python3 -BS -m "$m.richer" --work "$work" --observations "$observations"
```
