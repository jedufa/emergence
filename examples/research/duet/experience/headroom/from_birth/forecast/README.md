# A pre-challenge behavior forecast caught all 14 survivors

Before examining the high-risk outcomes, we flagged **17 of 256 new
populations**. Fourteen of the 17 survived. None of the other 239 did.
The same forecast caught all 12 populations that survived with both
neighboring signs replaced in separate trials and died with the seventh replaced.

The result concerns the [designed seven-step task](../../PLAN.md).
Agents started with a prepared foraging policy, a visible clock and
two empty extra memory strands. The environment supplied a site sign.
A negative sign seven ticks earlier at the same site allowed food to
spoil. Moving could break this relationship. A supplied growth operation
could link a new memory position and move an existing output to it.
Each agent faced a personal charge from its first decision, one energy
unit with probability equal to its current memory width divided by 128.
An empty circuit owed nothing. Here the maximum width was 12.

## What was known before the challenge

All 256 populations reached the risk increase at 57,600. In the last
7,200 mild steps we sampled decisions on ticks 7 modulo 19. For each
agent with at least seven past observations, we scored its choice
twice, once with the seventh sign positive and once negative. Only that sign changed.
We included agents that had moved. These probes never controlled actions.

The response is the difference in the fraction of these decisions
choosing to gather, positive sign minus negative sign. We flagged a
population if its increase was at least **1.5 percentage points**.
The 47,582,721 eligible probes yielded one score per population.
Forty-two scores were positive, 89 negative and 125 zero.
Only the 17 at or above the cutoff counted as positive forecasts.

In the [24-key pilot](../RESULTS.md), the two largest responses belonged
to survivors. The [128-key repeat](../repeat/README.md) had four intact
survivors, the four highest scores. We chose the cutoff after seeing
that ordering. We then [fixed it](PLAN.md) before the new runs.
The previous histories are excluded from both tests.

## Two predeclared outcomes

Survival means at least one living agent at 72,000. The primary outcome
was survival without intervention. For the second, we additionally
required survival in both separate challenges replacing sign six and
sign eight, and extinction when replacing sign seven. Every challenge
began with the actual state at 57,600. The substitutions replaced the
specified sign only at scoring with a separately keyed fair sign which
could equal the original. Memory continued to receive actual inputs.

| Outcome | Flagged | Unflagged | False alarms | Misses | Raw p | Adjusted p |
|---|---:|---:|---:|---:|---:|---:|
| Intact survival | 14/17 | 0/239 | 3 | 0 | 1.64 × 10⁻²⁰ | 3.28 × 10⁻²⁰ |
| Intact plus the specific age pattern | 12/17 | 0/239 | 5 | 0 | 4.86 × 10⁻¹⁷ | 9.72 × 10⁻¹⁷ |

Both passed the planned 0.05 cutoff. Each [one-sided Fisher test](data/tests.csv)
asks how likely this much overlap or more would be with fixed numbers
of flags and successes. We doubled both probabilities for two tests.
The second outcome is a subset of the first. The unit is a seed.
The results support enrichment within this design. They neither
establish the cause of the association nor guarantee zero future misses.

## Where the forecast failed

Replacing sign six left 13 populations alive, replacing sign seven
left zero and replacing sign eight left 14. The last 14 include one
intact failure. All 14 intact survivors went extinct between 653 and
1,210 ticks into the challenge with sign seven replaced. Even the
neighboring substitutions altered scores in every one of the 12
histories that survived both. An altered score need not change an action.

The table covers every response false alarm plus the cases where the
response and depth forecasts disagreed. Entries under the four
challenge conditions are living agents at the endpoint.

| Seed | Response in percentage points | Depth ≥7 at switch | Intact | Replace 6 | Replace 7 | Replace 8 |
|---|---:|---:|---:|---:|---:|---:|
| 3802901680 | +10.181 | 441/512 | 512 | 0 | 0 | 485 |
| 3804046542 | +2.972 | 314/512 | 512 | 479 | 0 | 0 |
| 3803316199 | +2.291 | 320/512 | 0 | 0 | 0 | 474 |
| 3802408205 | +1.982 | 134/512 | 512 | 512 | 0 | 512 |
| 3804540017 | +1.671 | 127/512 | 0 | 0 | 0 | 0 |
| 3804836102 | +1.609 | 33/512 | 0 | 0 | 0 | 0 |
| 3804007064 | +1.469 | 220/512 | 0 | 0 | 0 | 0 |

The [structural benchmark](data/benchmark.csv) flagged populations
with at least a third of living agents carrying a path seven or more
positions deep. It flagged 15, of which 14 also met the response rule.
It caught 13 of the 14 intact survivors and 11 of the 12 specific cases.
It missed 3802408205 on both. The response forecast caught this case
at the cost of more false alarms overall. We did not test either
forecast for superiority over the other.

## Checks and records

The simulation wrote development and challenge rows together. A
separate reader took only the header and first 24 rows of each case.
[All 256 forecasts](data/predictions.csv) were committed locally at
`1e15f9998d3c58483f6cecf11d26ff91e0ceb226` before examining outcomes.
The [public copy](https://github.com/jedufa/emergence/commit/6d85d09b62bb933846d219251e59b7f419ee1463)
precedes the [outcome tables](https://github.com/jedufa/emergence/commit/6387cf4e9feba2ddf9646a9be7d1e19caea4cd09)
in branch history.
The forecast file SHA-256 is
`1d6d81939c8495ee3e8da152104c3694b67e547549219bda120d241ecd9565e4`.
An independent calculation checked both flags with rational arithmetic
and reproduced the two exact probabilities by counting possible sets
of flagged seeds at fixed survivor identities.

We kept 10,240 main windows and 160 more from [four cases replayed
with alternate compiler settings](data/controls.csv). The [reproduction
guide](REPLAY.md) explains how to check both sets. All four alternate replays matched byte for byte and
all four were intact failures. There were no simulation retries.
The [full observations](data/origins.csv), [summary](data/summary.csv)
and [individual classifications](data/outcomes.csv) include failures.
These histories test a supplied signal with an evolving response.
The separate random-policy energy experiments ask a different question.
