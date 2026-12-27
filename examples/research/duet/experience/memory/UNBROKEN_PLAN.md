# Can the same population earn its way to a useful comparison?

Two encouraging interim observations motivated this test. Most of the first 47
[independent](../independent/PLAN.md) origins survived transfer after long
training. In the first 72 [in-place](INPLACE_PLAN.md) histories, 49 survived
an abrupt joint change from easier starting conditions, zero under duplication.
These looks informed the design. Neither group enters these estimates.
An old development seed, 1050000013, checked accounting and fork timing.

## Conditions fixed before collecting the new set

Run `python unbroken.py unbroken.csv --jobs 4 > unbroken-effects.csv`.
Use `--score-only` for saved rows. Generate 96 distinct seeds in order from
NumPy default_rng(170091), integers in [1700000000,1900000000). No host,
replacement, culling or selection on success. A world is the unit of analysis.
A technical retry must preserve its seed and full schedule.

Use [the ranked circuit](PLAN.md) from zero alleles and states. Each of the 256
founders starts with exactly 30 energy and a native foraging cutoff of 64
on both copies. Every child receives 30. Each parent must have 60 to pay 15.
Only the first payment necessarily requires earning 30 net. Both mutation
systems run throughout. The circuit has one scalar input, the agent's ending
energy, sampled once per tick. The native policy still has its other inputs.
Keep symmetric jungle, divisor-four waste exchange and eight-tick hazard blocks.

Train for 24 intervals of 2,400 ticks at risk 144/1,024. At tick 14,400,
challenge an exact copy at 384/1,024 for 14,400 further ticks (early).
At tick 57,600, fork four exact copies for the same duration, maintaining all
state, placement, clock and future random draws, with no transfer or reset.

| Arm | Risk per 1,024 | Scoring |
| --- | ---: | --- |
| hard | 384 | intact |
| repeat | 384 | duplicate most recent level |
| mild | 144 | intact |
| mild_repeat | 144 | duplicate most recent level |

Duplication intervenes in action scores only once two post-fork readings
exist. Preserve the actual updates. Count in four 3,600-tick windows,
clearing only measurement flags at boundaries. Late breeders are the sum
of the last two counts of children born and themselves becoming parents
within the same window. Omit cross-window first payments from this endpoint.
Include extinct origins with zero later activity. Check all 44 records.

## Decision rule

Use the paired world bootstrap with 20,000 common resamples, seed 170092.
Two-sided Bonferroni percentile limits use 0.025/8 and its complement.
The eight contrasts cover six survival differences and two breeding counts.

1. Hard survival minus 50%.
2. Hard minus repeat survival.
3. Hard minus early survival. This includes changes in clock and ecology.
4. Hard minus repeat late breeders.
5. Mild minus mild_repeat survival.
6. Mild minus mild_repeat late breeders.
7. Hard minus mild survival.
8. Interaction on survival, (hard − repeat) − (mild − mild_repeat).

Require positive lower limits on 1, 2 and 4 for a majority with a timing
benefit in the harder world. Require 3 separately for an advantage from
the later starting state, and 8 for stronger dependence under stress.
Negative upper bounds indicate reversals. Report all intervals and arms.
This still builds in a short directed computation, an opportunity for
spoilage to persist and a carefully chosen founding policy.
