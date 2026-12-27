# Can delayed personal feedback spread from rarity?

In the [personal outcome study](../PLAN.md), delaying the sign of energy change by one extra tick increased breeding children while reducing net harvest. Population performance alone does not establish that a rare inherited change spreads. This CPU follow-up reuses the 96 trained sources and tests fresh host placements. It does not independently repeat discovery.

## Fixed design

Use [timing.cpp](timing.cpp) and [timing.py](timing.py). Replay sources 1070000009 + 2113i for i from 0 through 95 under the original six-stage schedule. Verify pure transfers on archived hosts 1080000021 + 2143i against `personal.csv` from the study frozen at `fcefc80`. Check the 19 population, harvest and action counters from `alive` through `after_pos`. Exclude those old hosts from estimation. On the first old host, marking every founder and toggling latency must reproduce the opposite pure state.

Use fresh hosts 1130000009 + 2153i. Copy whole paired genomes onto 256 scattered founders with the original transplant draw. Missing donors give the ordinary starting policy and a blank circuit. Keep every origin, including extinctions. Run each arm to 3,600 ticks or extinction, recording zero survivors after extinction and preserving cumulative counts. Never select by survival or replace a missing source. Repeat technical failures on identical inputs only.

Use the original eight-tick hazard, risk 384/1,024, gain 96, balanced parent payments of 30, eligibility 30 and one extra waste removal per site per tick. Both mutation sources are off in recipients. Recombination and competition continue. Both responses retain recurrence. `own` uses the just-completed change sign for the next decision. `delayed` uses one additional tick of lag, initially zero. Newborns start with zero lag and hidden state. The original mode called `immediate` disables recurrence and is excluded.

For each pure background, run its matched neutral marker and the same marker acting as a dominant switch to the other latency. The six arms use the same starting state and risk draws. Rank founders by an independent counter draw (domain 0x71cf24, UID breaks ties). Mark both copies in the first 16. Each child inherits a random copy from each parent at a separate unlinked locus (domain 0x71cf25, two independent bits per child). One or two marked copies switch timing. Both directions therefore test dominance of the invader separately. The neutral marker has no action effect. Its terminal native state, circuit and population totals must agree with the unmodified pure simulation.

## Decision rule

Use the paired [bootstrap](../../../delay/paired.py) with 20,000 common resamples of 96 whole origins, NumPy seed 1135007. One family of ten differences uses two-sided percentile bounds at 0.025/10 and 1 − 0.025/10. Record wins, ties and losses. An interval spanning zero is inconclusive, and sparse or constant outcomes require caution.

1. For pure delayed minus pure own, compare distinct recipient-born children that became parents and net harvest (earned minus lost). The population tradeoff requires the former interval wholly positive and the latter wholly negative.
2. In each direction compare active terminal copy frequency to 1/16, the founding frequency. Also compare active minus matched neutral for terminal frequency, absolute terminal copies and marked founder parent credits. Frequency is copies divided by twice the live population, zero on extinction. Each marked founder gets one credit per child, even if both parents were marked.

Call a finite-horizon invasion advantage only when all three frequency and absolute-copy comparisons in that direction have positive adjusted lower bounds. Report parent credits separately. A failure to pass leaves the criterion unmet. It cannot establish absence or permanent exclusion. Show survival, terminal population and retention alongside frequency. If survival differs, report its contribution and avoid attributing the result solely to competition among survivors. Also report spoiled nonempty gathers, risky attempts, earned and lost intake separately. Net harvest excludes birth payments and metabolic costs.

## Reproduction

From this directory use Python with NumPy and g++ supporting C++20. Supply the archived path and choose new CSV paths. The executable runs up to three CPU workers.

```bash
python3 -B timing.py replay replay.csv --personal /path/to/personal.csv
python3 -B timing.py run timing.csv
python3 -B timing.py score timing.csv > effects.csv
python3 -B timing.py arms timing.csv > arms.csv
```
