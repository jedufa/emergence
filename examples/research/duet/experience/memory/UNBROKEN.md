# One continuous population, from zero circuit to a harder environment

**72 of 96** populations survived 14,400 ticks of high risk after
57,600 ticks of evolution, against **0** with timing blocked.
An earlier copy of each world faced the same length of high risk at
tick 14,400. **0** of those survived. No transfer or replenishment
was required. Each source began with 256 founders at exactly 30 energy,
a gathering cutoff of 64, two blank units and a requirement of 60
before either parent can pay 15. Every child received 30. All source
and challenge intervals kept both mutation systems active.

The [plan](UNBROKEN_PLAN.md) at 971189e was motivated by interim observations
from two other studies. These 96 seeds are separate. Early and late
branches inherit the entire population, physiology, site fields and clock.
Their challenge periods therefore differ in time, gene frequencies,
population composition and site histories. See the [transfer test](../independent/RESULTS.md)
for inherited changes measured in fresh environments.

## When did timing become essential?

At tick 14,400, 96 sources were alive. At 57,600 there
were 96. Each row below tracks its own branch in four
successive 3,600-tick intervals. Numbers are survivors out of the original
96. Late breeders are averaged over those same 96 and summed over the last
two intervals. An offspring has to be born and become a parent in the
same interval to count.

| Branch | 3,600 | 7,200 | 10,800 | 14,400 | Late breeders |
| --- | ---: | ---: | ---: | ---: | ---: |
| early | 1 | 0 | 0 | 0 | 0.0 |
| hard | 74 | 72 | 72 | 72 | 8,358.2 |
| repeat | 0 | 0 | 0 | 0 | 0.0 |
| mild | 96 | 96 | 96 | 96 | 9,313.8 |
| mild_repeat | 96 | 96 | 96 | 96 | 11,004.7 |

Mild branches keep risk 144 per 1,024. Hard and early branches use 384.
Repeat substitutes the current ending balance for the preceding one when
scoring actions after two post-fork readings. The actual input still
updates the controller. In the milder world 96 populations
survived even with timing blocked. This makes the interpretation conditional
on the environment. The intervention changes the action scores of an
already evolved circuit. It does not disadvantage survival everywhere.

Blocking timing yielded **1,691 more** late breeders per world under
mild risk, with a family interval of 1,432 to 1,948. This reversal occurred
in 89 of 96 paired origins. Under high risk the intact branch had 8,358
more. Reproductive throughput alone would favor the control in the milder
setting. See the [retrospective rankings](../independent/SIGNALS.md)
for how often that diagnostic would mislead.

## All eight paired contrasts

Survival differences are in percentage points. The family uses 20,000
paired resamples. A zero interval based on all ties does not bound the
risk of failure on new starts. Breeder counts use different window
boundaries from the 7,200-tick transfer study.

| Paired effect | Mean | Family interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| Hard survival above half | 25.00 pp | 12.50 to 36.46 | 72 / 0 / 24 |
| Hard, intact vs duplicate | 75.00 pp | 62.50 to 86.46 | 72 / 24 / 0 |
| Late vs early exposure to high risk | 75.00 pp | 62.50 to 86.46 | 72 / 24 / 0 |
| Hard breeders over duplicate | 8,358.2 | 6,933.4 to 9,653.4 | 72 / 24 / 0 |
| Mild, intact vs duplicate | 0.00 pp | 0.00 to 0.00 | 0 / 96 / 0 |
| Mild breeders over duplicate | −1,691.0 | −1,948.1 to −1,431.6 | 7 / 0 / 89 |
| Hard vs mild intact | −25.00 pp | −37.50 to −13.54 | 0 / 72 / 24 |
| Difference of timing effects, hard vs mild | 75.00 pp | 62.50 to 86.46 | 72 / 24 / 0 |

The continuous study checks state progression and aggregate births.
The detailed [first-payment audit](../independent/RESULTS.md) belongs
to the separate transfer experiment. No individual can acquire an older
energy value from this circuit before it first observes its own energy.
The native policy, the mechanism for storing values, and the persistent
food conditions were designed.
