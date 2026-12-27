# Timing mattered without a transplant

All changes took place in the same living population, without supplying
fresh energy, founders or site fields. **64 of 96** survived the abrupt
increase in both risk and mating eligibility. None survived with the
latest energy level duplicated for scoring. Under an increase in risk
alone the corresponding counts were **75 and zero**. Both mutations
continued throughout. All three planned majority and timing criteria
passed in risk, both and ramp. See the [design](INPLACE_PLAN.md) at 82638de.

## Where the losses occurred

The source counts at 2,400-tick intervals were 96, 91, 84, 84, then 83
at every remaining check to 28,800. Those 13 losses count against every
continuation. Each of the next columns is another 1,800 ticks. Breeders
are summed over the four final windows and averaged over all 96 starts.
An individual must be born and first pay within one window to count.

| Arm | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | Late breeders |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hold | 83 | 83 | 83 | 83 | 83 | 83 | 83 | 83 | 8,086.4 |
| price | 83 | 83 | 83 | 83 | 83 | 83 | 83 | 83 | 8,600.2 |
| risk | 75 | 75 | 75 | 75 | 75 | 75 | 75 | 75 | 8,719.9 |
| risk_off | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0 |
| both | 70 | 66 | 65 | 65 | 64 | 64 | 64 | 64 | 7,177.9 |
| both_off | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0 |
| step | 83 | 83 | 74 | 73 | 73 | 73 | 73 | 73 | 8,027.5 |
| ramp | 83 | 75 | 75 | 75 | 75 | 75 | 75 | 75 | 8,385.4 |
| ramp_off | 37 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0 |

At the original risk, increasing required reserves from 31 to 60 cost
no lives at the population level. At high risk it cost 11 populations,
all in the same direction. Hazard and mating eligibility therefore
interacted. Each parent still transfers 15. The difference is how much
reserve the parent must accumulate before spending.

The ramp had two more survivors than the step with the same scheduled
mean risk. Its adjusted lower limit was zero, and its breeder interval
also crossed zero. Comparing the ramp to an immediate increase would
mix a change of schedule with lower cumulative exposure. No unique
benefit of gradual change is established.

## Paired results

Survival differences are in percentage points. The intervals use one
family of 16 contrasts, resampling whole origins 20,000 times. A zero
interval with 96 ties describes these observations only.

| Paired effect | Mean | Family interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| 60 vs 31 at risk 224 | 0.00 pp | 0.00 to 0.00 | 0 / 96 / 0 |
| 60 vs 31 at risk 384 | −11.46 pp | −21.88 to −3.12 | 0 / 85 / 11 |
| 384 vs 224 with eligibility 31 | −8.33 pp | −17.71 to −1.04 | 0 / 88 / 8 |
| 384 vs 224 with eligibility 60 | −19.79 pp | −32.29 to −9.38 | 0 / 77 / 19 |
| Joint change beyond adding main effects | −11.46 pp | −21.88 to −3.12 | 0 / 85 / 11 |
| Ramp vs step, survival | 2.08 pp | 0.00 to 7.29 | 2 / 94 / 0 |
| Ramp vs step, breeders | 357.9 | −57.5 to 917.1 | 40 / 21 / 35 |
| risk survival over half | 28.12 pp | 14.58 to 39.58 | 75 / 0 / 21 |
| risk survival over duplicate | 78.12 pp | 64.58 to 89.58 | 75 / 21 / 0 |
| risk breeders over duplicate | 8,719.9 | 7,165.2 to 10,026.9 | 75 / 21 / 0 |
| both survival over half | 16.67 pp | 2.08 to 30.21 | 64 / 0 / 32 |
| both survival over duplicate | 66.67 pp | 52.08 to 80.21 | 64 / 32 / 0 |
| both breeders over duplicate | 7,177.9 | 5,579.0 to 8,698.4 | 64 / 32 / 0 |
| ramp survival over half | 28.12 pp | 14.58 to 39.58 | 75 / 0 / 21 |
| ramp survival over duplicate | 78.12 pp | 64.58 to 89.58 | 75 / 21 / 0 |
| ramp breeders over duplicate | 8,385.4 | 6,868.0 to 9,684.9 | 75 / 21 / 0 |

Earlier generations still used eligibility 31. See the
[continuous full-earning test](UNBROKEN_PLAN.md) for a separate experiment
that closes that route from the first tick.
