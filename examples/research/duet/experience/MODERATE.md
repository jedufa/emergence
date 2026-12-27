# Independent replication with a constant training environment

**95 of 96** intact transfers survived the hard test. The earlier discovery group gave 94 of 96. This time **76 of 96** survived even when every offspring needed to gain its full starting energy of 30 before it could reproduce. Removing the earlier reading just at units with exactly opposite input weights eliminated every one of those 76 successes.

All 96 sources survived the full 14,400 ticks. They faced a constant 224 chances in 1,024 of spoilage (21.875%). Fresh hosts faced 384 in 1,024 (37.5%) from the start. Every site held its risk outcome for eight ticks with a separate phase. The [frozen protocol](MODERATE_PLAN.md) specifies 96 previously unused seeds and hosts. We did not select survivors or seed them with a working circuit.

## The combination that replicated

Each of 256 ordinary foragers starts with an empty three-unit circuit and two copies of 36 zero coefficients. New coefficients arise through mutation. Each unit can modify any of the seven competing action scores. Individuals receive their own energy before and after each tick, each centered at 32. No difference, warning, clock or label for successful intakes is supplied. The world provides the observations, a reason to compare them and a native policy already capable of foraging. It supplies a one-tick delay in the input.

Each parent transfers 15 units. An offspring receives 30. Standard training eligibility is 31. The second test raises eligibility to 60 in the host, requiring a gain of at least 30 before the first payment. All runs use symmetric native jungle dynamics and local mass-conserving waste exchange with divisor four. Ordinary decay continues. No additional waste sink is used. See [the family audit](parity/PAYMENTS.md) for a separate experiment that measured first payments under the 31 rule.

## Every test arm

| Eligibility | Input | New mutation | Alive at 1,800 | At 7,200 | At capacity at 7,200 | Mean late breeders |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 31 | Both readings | Off | 95 | 95 | 95 | 8,912 |
| 31 | Latest twice | Off | 3 | 0 | 0 | 1.04 |
| 60 | Both readings | Off | 78 | 76 | 8 | 6,035 |
| 60 | Latest twice | Off | 0 | 0 | 0 | 0 |
| 60 | Suppress opposed differences | Off | 0 | 0 | 0 | 0 |
| 60 | Both readings | On | 78 | 57 | 0 | 3,489 |
| 60 | Latest twice | On | 0 | 0 | 0 | 0 |

All denominators are 96. Late breeders are individuals born and becoming parents in the last 5,400 ticks. New mutation off still permits mating, segregation and selection. Suppression duplicates the latest reading only for each unit whose two current expressed input coefficients are nonzero and equal in magnitude with opposite signs. Its recurrent terms remain intact. Those weights would otherwise compute a scaled difference. The [earlier mechanistic study](PAIR.md) tested the converse intervention and controlled individual decisions.

## All planned differences

| Measure | Mean | Family interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| Survival above half at 31 | 49.0 pp | 44.8 to 50.0 | 95 / 0 / 1 |
| Breeders over latest twice at 31 | 8,911 | 8,470 to 9,281 | 95 / 1 / 0 |
| Survival above half at 60 | 29.2 pp | 17.7 to 39.6 | 76 / 0 / 20 |
| Breeders over latest twice at 60 | 6,035 | 5,097 to 6,911 | 77 / 19 / 0 |
| Breeders over suppressing opposed differences at 60 | 6,035 | 5,097 to 6,911 | 77 / 19 / 0 |
| Survival above half at 60 with ongoing mutation | 9.4 pp | −4.2 to 22.9 | 57 / 0 / 39 |
| Breeders over latest twice at 60 with ongoing mutation | 3,489 | 2,681 to 4,284 | 76 / 20 / 0 |
| Survival cost of stricter eligibility | 19.8 pp | 9.4 to 31.3 | 19 / 77 / 0 |

All effects include all starts. Intervals use 20,000 common origin resamples with Bonferroni percentile tails over eight effects. The first two joint criteria passed. Continuing mutation showed a clear breeder advantage over duplicated input but missed the majority survival criterion. Between 1,800 and 7,200 ticks these hosts lost 21 populations, compared with two when mutation was disabled. The comparison between these mutation conditions is descriptive.

The current evidence supports transfer and a particular computation. It leaves sustained adaptation under mutation unresolved. Success in a host founded by already evolved genomes cannot tell us whether the 60-unit threshold would permit those genomes to arise from scratch. This replication had no ramp comparison and no long continuation. The [36,000-tick extension](PAYMENT.md) used the earlier ramp sources.
