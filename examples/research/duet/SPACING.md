# Is repeated exposure helpful once recency is controlled?

The [withdrawal study](ABSENCE.md) observed 60 successful transfers out of 80 after intermittent exposure, compared with 46 front-loaded and 50 at constant weak risk. It also saw 64 when all new mutation stopped, compared with 23 with both mutation sources active during the B-only period. There are two open questions. Was the timing benefit just a shorter gap since the last A exposure? Was change in the circuit or native genome more important to the loss?

## Fixed design

Use spacing.cpp and spacing.py with 96 new origins, 910000021 + 2141i and host 920000011 + 2017i, i from 0 to 95. Use the same balanced sign conventions, 14,400-tick sequential development, 6,144-tick intervention, fixed-input probes and 1,800-tick frozen transfers as the previous study. Both hazards are restored in each continuing source for 1,800 ticks with mutation on. Keep all starts, including extinctions. Do not select by earlier outcomes. A technical retry uses identical inputs. The smoke check reuses one development origin only.

Divide the 6,144 ticks into 96 blocks of 64. Use zero-based half-open intervals. B hazard always applies at full exposure. Both signs remain visible. Except for uniform risk, A hazard applies at full exposure in the indicated blocks and is absent elsewhere. Selection, reproduction and segregation continue in every arm.

| Arm | A exposure | Mutation during intervention |
| --- | --- | --- |
| both | All blocks | Both |
| only_b | None | Both |
| no_mutation | None | Neither |
| no_network | None | Native mutation only |
| no_native | None | Circuit mutation only |
| pulses | First two blocks of every eight | Both |
| ends | [0,12), [78,90) | Both |
| middle | [0,2), [35,55), [88,90) | Both |
| recent | [66,90) | Both |
| last | [88,90) | Both |
| front | [0,24) | Both |
| uniform | All blocks at quarter probability given a bad A sign | Both |

Pulses, ends and middle have 24 exposed blocks, identical first and last exposed ticks, the same exposure midpoint and 384 final ticks without A. Middle also matches the first and last pulse durations. Recent matches total and final exposure. Last matches only the final pulse. Uniform matches expected risk over time. Realized costs to agents can differ.

## Analysis

Report thirteen paired effects, in order. Effects 1–12 are differences in survival of fresh recipients at 1,800 ticks.

1. Pulses minus only B.
2. Pulses minus front.
3. Pulses minus recent.
4. Pulses minus ends.
5. Pulses minus middle.
6. Pulses minus last.
7. Pulses minus uniform.
8. Recent minus front.
9. No mutation minus only B.
10. No network mutation minus only B.
11. No native mutation minus only B.
12. No network mutation minus no native mutation.
13. Same comparison as 12 on the A response before recipient evolution, lag 2 conditional on favorable B.

Draw 20,000 common paired resamples of complete origins with NumPy default_rng(91477) and report two-sided Bonferroni percentile intervals at tails 0.025/13 and 1−0.025/13. Require positive lower bounds on both 4 and 5 for an advantage from distributed exposure with first and last exposure and mean timing controlled. Report 3 and 8 separately as tests bearing on recency. Require both 12 and 13 to exclude zero in the same direction to distinguish the two mutation interventions on both endpoints. Other directions apply to their individual endpoints only. No equivalence claims. The interventions affect the supply of variants and their subsequent selection together. They cannot isolate the action of any one mutation. Remaining diagnostics are exploratory.
