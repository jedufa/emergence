# Can adaptation survive a change without a new world?

The [ranked study](ACQUIRED.md) reset age, placement, reserves, site fields and internal state on transfer. This test preserves them. All changes happen inside continuously evolving sources with no restarts. The [longer training study](DURATION_PLAN.md) and [contest](../contest/PLAN.md) were still running when we chose this follow-up. In the first 43 duration cases, intact ordinary transfer rose from 22 after 14,400 ticks to 32 after 28,800. The four old development origins are reserved for technical checks of the switches. No development data enter the estimates.

Run [inplace.py](inplace.py) and [inplace.cpp](inplace.cpp) from this directory with `python inplace.py inplace.csv --jobs 3 > inplace-effects.csv`. Use `--score-only` for an existing file. Draw 96 new distinct source seeds in order from NumPy default_rng(140310), integers 1,400,000,000 inclusive to 1,500,000,000 exclusive. Check collisions before use. There is no host key.

## Continuous histories

Begin with the zeroed two-unit, one-ending-level, ranked controller from [the original protocol](PLAN.md) and native W32 founders. Train at risk 224/1,024 and eligibility 31 for 28,800 ticks. Continue both mutation systems, eight-tick site blocks, symmetric jungle and divisor-four waste exchange throughout. Each parent transfers 15. Every child receives 30. Changing eligibility changes the required balance and leaves the fee unchanged.

At tick 28,800 make nine exact copies of the living world. Preserve clock, positions, relationships, genomes, hidden states, site fields, age, health, energy and stochastic schedule. Each copy runs up to 14,400 further ticks. Common draws are thresholded at the stated risks. The same world may react to changes in eligibility and risk through different subsequent event histories. Never replace extinct starts. Allow only technical reruns with identical inputs.

| Arm | Eligibility | Risk during first 4 × 1,800 ticks | Risk for final 7,200 | Readout |
| --- | ---: | --- | ---: | --- |
| hold | 31 | 224 throughout | 224 | Intact |
| price | 60 | 224 throughout | 224 | Intact |
| risk | 31 | 384 throughout | 384 | Intact |
| risk_off | 31 | 384 throughout | 384 | Duplicate latest |
| both | 60 | 384 throughout | 384 | Intact |
| both_off | 60 | 384 throughout | 384 | Duplicate latest |
| step | 60 | 224, 224, 384, 384 | 384 | Intact |
| ramp | 60 | 244, 284, 324, 364 | 384 | Intact |
| ramp_off | 60 | 244, 284, 324, 364 | 384 | Duplicate latest |

Step and ramp have identical scheduled mean risks of 304/1,024 in the first half, with different timing. The abrupt 384 arm has higher cumulative exposure. Duplicating the latest reading changes only the action scores, preserving the actual update at each decision. The intervention starts once the individual has two post-switch readings. Hidden states before that point remain intact. Each 1,800-tick interval resets counting flags only. Sum the four final interval counts of distinct offspring born and becoming parents in the same interval. Cross-boundary parenthood is excluded. This count cannot be directly compared with a single 5,400-tick window from other studies.

## Fixed analysis

Use 20,000 common resamples of the 96 original worlds with NumPy seed 140311. Use two-sided Bonferroni percentile limits at 0.025/16 and its complement in one family. Include every origin with zero activity following extinction.

* Compare terminal survival under higher minus lower eligibility at each of the two constant risks. Compare higher minus lower risk at each eligibility. Interaction is both minus price minus risk plus hold.
* Compare ramp minus step on terminal survival and the sum of late breeding children.
* In risk, both and ramp, test terminal survival above half, survival minus the corresponding duplicate arm, and the sum of late breeding children minus that same control.

Require positive lower bounds on both contrasts against duplication for a timing benefit within a continuously evolving population. Require the above-half criterion as well for a majority claim. Report negative upper bounds as reversals and the remaining intervals as unresolved. Keep onset losses and all nine trajectories visible. These arms test persistence through a change in conditions. The first 28,800 ticks still use the easier eligibility rule.
