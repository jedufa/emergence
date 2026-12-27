# Selection found a way to subtract two readings

**73 of 96 populations survived transfer at 37.5% site risk. None survived with just the earlier or just the latest energy reading duplicated.** The three-unit network started at zero. With no warning signal or reward for classifying food, it evolved a response to changes in the individual's own energy.

The distinction from the [supplied sign study](EARNED.md) is precise. We gave the controller its own energy before and after each completed tick, each centered at 32. We supplied the one-step history and a native forager. The simulator never supplied the difference, which units should use which input, or how they should affect actions. The timing of changes is useful because a site's actual food risk persists for up to eight ticks. The observations also reflect costs and mating.

## Evidence for subtraction

One unit has two inherited input weights. Whenever they are nonzero and opposite, the input sum is exactly proportional to the change in energy. For example, weights −2 and +2 give

```text
−2 × (before − 32) + 2 × (after − 32) = 2 × (after − before)
```

The unit then adds its recurrent terms and takes a sign. Other units and the ordinary policy still contribute to the action. That algebra alone cannot show whether the behavior uses the comparison. Three further checks matter.

1. **Inheritance.** Before the first host decision, all 73 surviving donors had transmitted opposing input weights to a majority of sampled founders. The [full coefficient census](opposed/README.md) found 17,810 such founders among 24,576 across all starts. In 6,027 a unit guaranteed the sign of any nonzero change, directly or reversed, even against all 27 previous hidden states. Seven successful hosts had no founder with that stronger guarantee.
2. **Intervention.** We removed access to the earlier reading only at units with exactly opposing weights by substituting the latest reading there. Only six hosts survived. Giving only those units direct access to the earlier reading retained all 73. Both interventions preserve recurrent connections. The weights can change through recombination, so the intervention is reassessed at every update.
3. **Action.** We reconstructed 10,614,658 late decisions after the site update. All matched. In 1,750,532 eligible cases the agent had just gathered a nonempty amount and its energy changed. Holding current energy and hidden state before the update fixed, we varied only the earlier reading. Gather occurred only after a rise in 1,512,833 pairs, only after a fall in 242, in both in 100,570, and in neither in 136,887. That is a net **86.41 percentage points** pooled. With equal weight per origin, including zero for the 23 missing late samples, it was **65.64 points**. Hypothetical readings need not both have been physically possible.

This is evidence that a specific arithmetic comparison evolved and affected foraging. It does not show that the circuit acquired its own delay. The [single-level study](level/RESULTS.md) addresses that harder question in a different ecology.

## Acquisition and survival

Training used 96 fresh origins for six stages of 2,400 ticks. Successive living counts were 96, 96, 77, 73, 73 and 73. Losses occurred on the way to full risk. Every living source produced a surviving intact host. Each missing source supplied blank founders that failed. All arms include all 96 starts. The host received only genomes. Its sites, positions, population, energy and individual memories were freshly initialized.

| Recipient | Alive at 1,800 | Alive at 7,200 | Mean late breeders |
| --- | ---: | ---: | ---: |
| Ordered pair | 73 | 73 | 6,088 |
| Final level twice | 7 | 0 | 21 |
| Initial level twice | 0 | 0 | 0 |
| Both inputs zero | 0 | 0 | 0 |
| Order reversed | 1 | 1 | 108 |
| Duplicate latest only on actual food intake | 1 | 0 | 0.56 |
| Remove differences only at opposed units | 14 | 6 | 549 |
| Keep earlier input only at opposed units | 73 | 73 | 6,031 |
| Cut recurrent connections | 73 | 73 | 5,862 |
| Risk independent each tick | 5 | 0 | 0.08 |
| Mutation continuing | 73 | 73 | 7,057 |
| Mutation continuing, final twice | 1 | 0 | 0 |

All intact survivors finished at the 512-agent cap. Across all late intact decisions, 37.3% occurred at spoiled sites, which accounted for 18.9% of gather attempts. After a rise, the pooled gather rate was 91.9%. After a fall, it was 6.3%. These observational rates mix energy, history and location. The controlled action result above isolates the earlier input.

## All planned differences

The [frozen protocol](PAIR_PLAN.md) specifies 20,000 common resamples of the origins, with two-sided Bonferroni percentile limits over eleven comparisons. All eleven lower limits are positive.

| Contrast | Mean | Family interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| Intact survival above 50% | 26.0 pp | 12.5 to 37.5 | 73 / 0 / 23 |
| Same with mutation continuing | 26.0 pp | 12.5 to 37.5 | 73 / 0 / 23 |
| Breeders over best single or zero | 6,066 | 5,002 to 7,054 | 73 / 23 / 0 |
| Breeders over reversed order | 5,979 | 4,914 to 7,003 | 72 / 23 / 1 |
| Net live response | 65.64 pp | 54.18 to 76.21 | 73 / 23 / 0 |
| Breeders over suppressing food differences | 6,087 | 5,022 to 7,077 | 73 / 23 / 0 |
| Breeders over losing opposed differences | 5,539 | 4,402 to 6,627 | 69 / 23 / 4 |
| Keeping only opposed vs duplicating latest | 6,010 | 4,973 to 6,982 | 73 / 23 / 0 |
| Breeders over recurrence cut | 225 | 56 to 409 | 42 / 23 / 31 |
| Survival over independent risk | 76.0 pp | 62.5 to 87.5 | 73 / 23 / 0 |
| Continuing mutation over duplicating latest | 7,057 | 5,830 to 8,196 | 73 / 23 / 0 |

Cutting recurrence preserved survival and increased average net harvest from 1,134,847 to 1,163,763. Older state increased the reproductive count slightly while feeding efficiency and competitive fitness remain separate questions. The experiments on [constant pressure](STATIONARY.md) and [higher eligibility](PAYMENT.md) address the roles of the initial schedule and endowment.
