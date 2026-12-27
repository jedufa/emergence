# Dual forecasts on fresh origins under local waste transport

**Of 96 fresh starts, 33 survived transfer after joint plateaus and 20 after the original schedule. The adjusted intervals leave the survival advantage unresolved.** Every origin with a living donor yielded a persistent, breeding recipient through tick 7,200. Under the joint schedule all nine disruptions eliminated their recipient populations by tick 611. All four prespecified contrasts for the use of information passed.

The [prospective plan](PLAN.md) and executable were published at `cc4e46e9566799422c9ee26f6909752e642e6bdf` before running these origins. They are separate from the [12-origin schedule screen](README.md). Both schedules start with zero recurrent coefficients. They use the same local transport rule, native decay, mutation and reproduction during training. Joint plateaus change both the relative timing and the total risk during preparation.

## Where the losses occurred

Counts give living populations among the same 96 origin pairs at each checkpoint. Frozen transfer disables both forms of new mutation and retains recombination. Continuing transfer keeps native mutation and the circuit rate at 8 per 1,024.

| Checkpoint | Recovery schedule | Joint plateaus |
| --- | ---: | ---: |
| Training tick 3,600 | 96 | 96 |
| 6,000 | 83 | 96 |
| 9,000 | 77 | 94 |
| 12,000 | 22 | 62 |
| 14,400, end of full exposure | 20 | 33 |
| Frozen transfer at 1,800 and 7,200 | 20 | 33 |
| Continuing transfer at 1,800 and 7,200 | 20 | 33 |

Most losses happened during training. From ticks 9,001 to 12,000 the original schedule lost 55 populations and the joint schedule lost 32. In the last 2,400 ticks at full difficulty they lost two and 29 respectively. The earlier separation narrowed sharply at full exposure.

For each schedule the set of living donors exactly matched both sets of successful intact transfers. The standard blank recipients used for missing donors all died by tick 647. Among intact transfers, seven origins succeeded under both schedules, 26 only under joint plateaus, 13 only under recovery, and 50 under neither. All surviving intact populations stayed at the capacity of 512 throughout the last 5,400 ticks. This held with ongoing mutation as well as with new mutation disabled.

## Six planned comparisons

Effects are paired means across all 96 starts. The first two are percentage points of survival. Others are additional late breeders per start under the joint schedule. Count each individual born in the final 5,400 ticks once if it became a parent during those ticks. For each origin with multiple controls, use the highest control count. Intervals use the planned two-sided Bonferroni adjustment for six comparisons.

| Comparison | Mean | Adjusted interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| Survival, joint minus recovery, frozen | +13.54 | −3.13 to +30.21 | 26 / 57 / 13 |
| Survival, joint minus recovery, continuing | +13.54 | −3.13 to +30.21 | 26 / 57 / 13 |
| Intact minus better unrelated sign, frozen | +8,195 | +5,227 to +11,395 | 33 / 63 / 0 |
| Intact minus best of four lag shifts, frozen | +8,195 | +5,227 to +11,395 | 33 / 63 / 0 |
| Intact minus feedback removal, frozen | +8,195 | +5,227 to +11,395 | 33 / 63 / 0 |
| Intact minus better unrelated sign, continuing | +8,655 | +5,529 to +12,019 | 33 / 63 / 0 |

Both unadjusted survival intervals were +1.04 to +26.04 points. The planned adjusted bounds cross zero. The two survival contrasts use the same origin outcomes, so they give one pattern of evidence.

Every frozen disruption yielded zero late breeders. That explains the three identical frozen information contrasts. Each of the 33 successful joint transfers supplied at least 23,484 late breeders when frozen and 24,329 with mutation continuing. The latter observation is descriptive. This study did not test a breeding advantage of mutation.

These results support dependence on both observed signs, their tested delays and recurrent feedback in frozen transfers. With mutation continuing, the study tested dependence on both signs only. Whole-population interventions leave open how often a single agent combines both inputs in a single decision. The evidence covers 7,200 ticks of transfer and does not establish indefinite persistence, a majority success rate, or discovery under ordinary W32 physics without transport.

## Checks and reproduction

All 3,456 checkpoint rows passed the independent demographic, decision, intake and waste checks in [audit.py](audit.py). The audit reconstructed all six contrasts with integer resampling weights and sorted percentile interpolation. The original scorer produced byte-identical output on reanalysis. A separate local replay using the interval routines from recovery.cpp matched the original 26 fields in all 252 checkpoints of seven origin pairs. These were the first four indices and the first examples of each remaining donor availability pattern, indices 6, 7 and 14, counting from zero.

From this directory use Python with NumPy and a C++20 compiler. The first command requires a new output file. Skip it to audit an existing pair of CSVs.

```bash
python3 compare.py confirm.csv --jobs 3 > effects.csv
python3 audit.py confirm.csv effects.csv confirmed_summary.csv
```

From the repository root run `python3 -m pytest -q examples/research/duet/ramp/test_ramp.py` for the synthetic fixtures. The summary contains population counts and sums across origins. The following SHA-256 digests identify the original files.

| File | Digest |
| --- | --- |
| confirm.csv | `3a53efbba6618ad2f08d7a94a8c391cf9cff524d072aff7061102346aefb17b2` |
| effects.csv | `7f71e7ea081e7da82b256a3c19bbd24c2326a25c4289d24570a96cb15e417d35` |
