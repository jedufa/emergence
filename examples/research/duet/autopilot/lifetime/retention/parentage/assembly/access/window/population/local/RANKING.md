# Nearby pairs predicted which controllers returned

29 December 2026 · [Registration](FORECAST.md) · [Counts](forecast.json) ·
[Spatial reconstruction](README.md)

At the beginning of each 120-tick window ask which familiar, currently
absent controllers will come back. Count the possible pairs of carriers,
then count only those within four steps. In comparisons of one returning
and one nonreturning controller in the same window, the nearby count
ranked the returning one higher **84.36%** of the time, with half
credit for ties. Counting all carriers scored **71.50%**. The increase
of 12.86 percentage points exceeded the specified five points.

Of 3,080 eligible observations, 2,108 had at least one pair of
carriers within four steps. **309** of these returned. The other
**972 had no returns** within that window. Closeness alone was a
poor guarantee. Most nearby combinations also did not return.
At 240 ticks three distant observations returned.

## What was compared?

At the pre-birth census each controller had occurred previously,
was absent at entry and missing at the most recent completed boundary,
and had two different components still present in the population.
Never-returning cases were included. A controller can occur in many
windows. The prediction is made before births on the first tick of
each window. The data are from one known historical population.

| Schedule | Informative windows | Comparisons | All pairs | Nearby | Difference |
|---|---:|---:|---:|---:|---:|
| 60 ticks | 148 of 240 | 14,345 | 69.70% | 83.53% | +13.83 pp |
| 120 ticks | 89 of 120 | 11,651 | 71.50% | 84.36% | +12.86 pp |
| First half at 120 | 58 of 60 | 10,939 | 71.30% | 84.03% | +12.73 pp |
| Second half at 120 | 31 of 60 | 712 | 74.58% | 89.54% | +14.96 pp |
| Exclude longest-gap type at 120 | 87 of 120 | 11,460 | 71.82% | 84.22% | +12.40 pp |
| 240 ticks | 46 of 60 | 8,437 | 73.84% | 85.58% | +11.74 pp |

Equal weight per informative 120-tick window gave 73.23% versus 86.18%.
Under the original weighting, adjacency alone scored 81.07%, nearest
distance 81.97% and recency 68.54%. Of 11,651 comparisons, 2,044
reversed a strict abundance error and 559 reversed a correct strict
ranking. The evidence includes the complete three-by-three matrix.
Rows are abundance loss, tie, win, columns are nearby loss, tie, win.

These ranks do not estimate a probability of success or an effect
of moving carriers. Individuals and types share their history. Even
the two time halves are related. Overall outcomes were known before
the ranking was designed.

## Reproduce

With the [three historical observation directories](README.md#reproduce),
run the following from the checkout root.

```sh
m=examples.research.duet.autopilot.lifetime.retention.parentage.assembly.access.window.population.local
python3 -BS -m unittest "$m.test_forecast"
python3 -BS -m "$m.forecast" --work "$work" --observations "$observations" --spatial "$spatial"
```
