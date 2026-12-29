# Distance still helped when the carrier counts matched

29 December 2026 · [Registration](MATCH.md) · [Counts](matched.json) ·
[All starts](PHASES.md) · [Other histories](../lost/spatial/README.md)

Compare a combination that returned with one that did not, at the same
time in the same population. Require the exact same number of carriers
for each component, disregarding which component comes first. The
abundance score always ties. The count within four lattice steps
distinguished the returning type better than chance ranking under
both registered comparisons.

Give half credit for each tie. First average over the comparisons
containing a particular return, then weight those return events equally.
Use only returns for which at least one matched comparison exists.

| History | Supported returns | Above half | Tied | Below half | Mean | All comparisons weighted equally |
|---|---:|---:|---:|---:|---:|---:|
| Survivor | 237 of 436 | 197 | 3 | 37 | 79.80% | 75.36% |
| Other entrants | 42 of 88 | 24 | 6 | 12 | 60.14% | 59.39% |

Fourteen of the 15 other histories contributed a match. Overlapping
windows reuse the same returns. They do not create new events. Counting
every comparison, the survivor had 4,903 wins, 1,256 ties and 1,180
losses. The other histories had 1,148 wins, 1,435 ties and 558 losses.

## Other restrictions

* Requiring an identical component left 175 and 25 matched returns.
  Event-weighted scores were 84.11% and 56.72%. In the latter group
  the comparison-weighted score fell to 46.85%. That conclusion is
  sensitive to weighting.
* Requiring both types to have last appeared on exactly the same tick
  left zero and one supported returns. This cannot separate location
  from time since loss.
* At the original, unshifted window starts, 38 of 309 and 16 of 30
  returns had matches. Their scores were 76.97% and 53.44%.

The observation is limited to these histories and the matched subset.
Other factors including behavior, relatedness and local occupancy can
vary with position. No controller was moved to test an intervention.

## Reproduce

Use the [survivor records](README.md#reproduce) and set `losses` and
`other` to the [two loss directories](../lost/spatial/README.md)
before reusing the variable names. All unfiltered comparison counts
and score numerators must agree with the two earlier analyses.

```sh
m=examples.research.duet.autopilot.lifetime.retention.parentage.assembly.access.window.population.local
python3 -BS -m unittest "$m.test_matched"
python3 -BS -m "$m.matched" --work "$work" --observations "$observations" \
  --spatial "$spatial" --losses "$losses" --other "$other"
```
