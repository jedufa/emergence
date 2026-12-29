# The value of an older observation reversed with the clock

[Plan](../../isolated_loop.md) · [All map-level outcomes](populations.csv) · [Totals](summary.json) · [Build checks](receipt.json)

The [selected population](../alternation/README.md) had survived long
runs of harmful food. We moved inherited controllers into isolated
organisms with zero acquired state and new locations. **The planned
test at 32 ticks per quality step went against the memory advantage.**
Replacing just the seventh most recent energy reading by the sixth
at scoring increased survival and living energy. The unexpected
advantage for intact history occurred at four ticks per step.

| Clock | Alive intact | Alive after replacement | Intact wins / losses | Living energy intact | After replacement | Immediate action changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 189 | 189 | 0 / 0 | 41,926 | 41,967 | 2 / 34,977 |
| 4 | 184 | 117 | 68 / 1 | 19,542 | 12,270 | 202 / 35,000 |
| 8 | 169 | 176 | 5 / 12 | 17,451 | 18,539 | 66 / 31,634 |
| 16 | 175 | 178 | 5 / 8 | 21,685 | 22,860 | 69 / 33,419 |
| 32 | 167 | 173 | 4 / 10 | 21,047 | 21,927 | 116 / 33,055 |

Each comparison has 192 related trials from one founder. Sixteen
donors each experienced four sites on three unseen address permutations.
Living energy counts zero at death. Wins and losses refer to matched
survival at 192 ticks. The last column changes only scoring at the
identical observed state on the intact path, for each age with seven
observations available. In the actual branches the replacement is made
on every eligible decision. The first different action can change later
exposure and survival.

## Other explanations

At four ticks, intact scoring gained 2,206, 1,839 and 3,227 energy
on the three maps. It beat the age-only oscillation (143 alive),
latest balance (118), two readings (73), three (143) and six (55)
in survival and living energy. Yet suppressing all private output
kept 150 alive with **22,696** energy, more than intact. At 32 ticks
the six-reading control kept only 129 alive but retained **29,884**
energy, again more than intact. At eight ticks three readings beat
intact on both endpoints. No single score captures these tradeoffs.

The substitution can disturb an alternating response even when the
older reading is not an informative forecast. These placements
share field ranks, donor ancestry and short lifetimes. There were
no mates or newborns. This does not establish a general advantage,
individual learning, or the mechanism of the population's persistence.

## Verification

The 9,600 paths contained 1,469,082 decisions. The two CPU builds
produced identical traces. The independent Python checks include
movement, fees, hidden risk, signed uptake, terminal accounting and
the alternating recurrence. A concurrent change to the checkpoint
signature interrupted the first rebuild. Restoring the default argument
fixed the older caller. Both builds were repeated and matched the
earlier completed trace. That repeat adds no trial.
