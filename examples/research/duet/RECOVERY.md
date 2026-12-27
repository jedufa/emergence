# Which environments support the discovery of a dual forecast?

Moving waste between adjacent sites made the original removal rate effective enough for some populations to acquire and transmit the two-sign behavior. **22 of 96** succeeded with conservative transport from start to finish. All 22 survived 7,200 ticks in fresh hosts even when both kinds of mutation continued. Most starts failed during acquisition. Extra removal during acquisition helped far more.

## Why we tried transport

In the [first 96 transfers](RESULTS.md), all 80 available donors succeeded with extra waste clearance and none did with ordinary clearance. Each occupied site gets one unit of waste per tick and each harvest adds its uptake. Ordinary clearance removes one per nonempty site. If an agent keeps gathering in place, the harvest waste can accumulate even with many vacant sites elsewhere. Waste impairs growth. Cold starts can look excellent before the depletion becomes apparent.

The following exploratory checks reused the first 16 earlier origins. Fourteen had available donors. The denominator remains 16.

- Increasing the minimum energy to reproduce while retaining the two 30-unit fees did little. In reserve.cpp, only minima 31, 34 and 42 produced any survivors under ordinary clearance through 3,600 ticks, with 2, 1 and 1 respectively. At minimum 30, ordinary, fourth-tick and every-tick supplemental clearance left 0, 4 and 14.
- [More movement](movement/README.md) incurred an energy cost even when blocked. A supplied response to waste helped reproduction but yielded at most three survivors at tick 1,800.
- [Changing placement](ecology/README.md) occasionally worked even with original physics. In the first comparison, adjacent pairs rescued two origins. Additional random placements occasionally worked as well.
- At each undirected edge, exchanging a quarter of the waste difference, rounded toward zero, kept **all 14 available transfers** alive for 7,200 ticks. During the final 5,400 ticks, ordinary clearance removed about 995 units per tick, including 483 on vacant sites. Moving waste did not remove any. The local rule changes both the environment and what the native policy can sense.

## Can we withdraw the extra clearance?

In taper.cpp, copy each source after its original 14,400 ticks. Continue at full exposure for another six intervals of 2,400 ticks each. Taper means one extra removal every 2, 3, 4, 6, 8 ticks and finally none. Measure the same residents after another 3,600 ticks of ordinary clearance or transfer their genomes before this last interval into fresh hosts. New mutation stops in both tests, breeding continues. Use threshold 30 in both tests even if eligibility differed earlier.

| Additional training | Sources after six intervals | Same residents after 3,600 | Fresh at 1,800 | Fresh at 7,200 |
| --- | ---: | ---: | ---: | ---: |
| Extra every tick | 14 | 3 | 1 | 1 |
| Ordinary throughout | 0 | 0 | 0 | 0 |
| Taper, original mutation | 1 | 1 | 1 | 1 |
| Taper, both mutations off | 12 | 11 | 7 | 6 |
| Taper, circuit rate 2 | 3 | 3 | 2 | 2 |
| Taper, circuit rate 16 | 0 | 0 | 0 | 0 |
| Taper, threshold 31 | 1 | 1 | 1 | 1 |
| Taper, threshold 38 | 0 | 0 | 0 | 0 |
| Extra every other tick | 13 | 4 | 4 | 4 |

The default source circuit rate here was 8 per 1,024. Native mutation remained on unless both stopped. All unrelated-sign controls died by 1,800 ticks. The high count under mutation suppression prompted a question about continued evolution. It does not show why those sources persisted. Selection and segregation were still active and no new mutation during testing was allowed.

## Independent comparison starting from zero weights

The [design](RECOVERY_PLAN.md) was committed at [49da740](https://github.com/jedufa/emergence/commit/49da740f1a7cf8527e30579c1603b5a3c22c5b44) before the new origins. All arms use the two delayed signs, balanced transfer and the ordinary circuit rate during selection. The table counts living populations per 96 starts. The last three columns cross each source environment with three recipient environments with new mutation off.

| Evolution environment | 3,600 | 6,000 | 9,000 | 12,000 | 14,400 | Ordinary host | Transport host | Extra removal host |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Transport | 96 | 77 | 69 | 24 | 22 | 3 | 22 | 22 |
| Extra removal | 96 | 91 | 91 | 69 | 68 | 0 | 66 | 67 |

The two rows with a surviving population differ most at the rise after tick 9,000. Even with extra removal, transfer to transport costs two of the 68 sources. Under the original placement and hazard schedule, ordinary clearance could support some already adapted donors. Here it failed to support acquisition. The intervention has a finite observed benefit. It does not make persistence automatic.

The transport-trained transfers survived in exactly the same 22 origins with exchange divided by eight instead of four, with ordinary mutation plus circuit mutation at 1 per 1,024, or with both kinds of mutation at the source rate. All 22 were at capacity at 7,200 in each of these tests. With full mutation the last 5,400 ticks produced at least 24,229 new breeding children and 15,914 changed circuit coefficients in each successful origin. The changed coefficients are counts of mutations in births, including variants that subsequently disappeared.

| Prespecified contrast | Mean | Family interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| Transport survival minus 50% | −27.1 pp | −38.5 to −14.6 | 22 / 0 / 74 |
| Survival vs ordinary throughout | +22.9 pp | 11.5 to 35.4 | 22 / 74 / 0 |
| Change training only, transport recipient | +22.9 pp | 11.5 to 35.4 | 22 / 74 / 0 |
| Change recipient only, transport training | +19.8 pp | 9.4 to 32.3 | 19 / 77 / 0 |
| Late breeders vs best unrelated input | +5,436 | 2,716 to 8,405 | 22 / 74 / 0 |
| Late breeders vs best mistiming | +5,176 | 2,472 to 8,143 | 21 / 74 / 1 |
| Late breeders vs feedback cut | +5,436 | 2,716 to 8,405 | 22 / 74 / 0 |
| Survival with full mutation minus 50% | −27.1 pp | −38.5 to −14.6 | 22 / 0 / 74 |
| Survival with reduced vs full mutation | 0 pp | 0 to 0 | 0 / 96 / 0 |

All means include every start. The family intervals use 20,000 common paired resamples across nine effects. The last point interval arises because every observed difference was zero. It provides no equivalence guarantee. Both reliability tests fell below the majority threshold. Both stage benefits and all three behavioral criteria passed.

None of the scrambled or feedback-cut populations survived to the second period. In **origin 980168897**, moving A to one tick instead of two left 512 residents and 24,957 late breeders. That is the single loss in the comparison with the strongest retiming. It is an important reason to keep interventions at origin level.

## What to try next

Address the drop before full exposure. A [development screen](ramp/README.md) tried shared plateaus and staggered exposure on 12 of these origins. Its selected schedule was frozen for a [new independent experiment](ramp/PLAN.md). Keep late births, environment and continued mutation explicit. Neither improved cleanup nor better survival alone demonstrates a new decision rule.

## Follow-up

See the [independent schedule result](ramp/RESULTS.md) and the [lineage audit](anomaly/README.md) of the exceptional mistimed transfer.
