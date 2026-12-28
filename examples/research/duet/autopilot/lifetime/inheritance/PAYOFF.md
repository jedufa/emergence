# No net immediate gain across the eleven separations

For the [eleven unmatched histories](README.md), **five actual choices
earned more energy than the last matching alternative and six earned
less**. The five gains summed to 29 units. The six losses summed to 29.
The net difference was exactly zero. This is a one-tick comparison
conditional on the divergence cases and endpoint survival in one
selected world. It is not evidence that different controllers have
equal fitness.

The [plan](PAYOFF_PLAN.md) held the body, fee, all previous actions
and feedback, world state, other occupants and random draws fixed.
At the first separation, all remaining alternative controllers chose
the same other action. In each disposable native world we substituted
the seven score differences for the first such competitor. An unchanged
copy reproduced the complete next state byte for byte. The alternative
copy changed only the focal winner. We never returned a changed state
to the historical world.

| Focal UID | Choice number | Actual | Alternative | Energy after action, actual | Alternative | Difference |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| 216297 | 19 | Rest | Gather | 5 | 8 | −3 |
| 216026 | 184 | Rest | Gather | 67 | 70 | −3 |
| 216555 | 55 | Rest | Gather | 77 | 83 | −6 |
| 216457 | 89 | Gather | Rest | 35 | 29 | +6 |
| 216441 | 112 | Rest | Gather | 172 | 178 | −6 |
| 216560 | 84 | Move | Gather | 45 | 50 | −5 |
| 216221 | 235 | Gather | Rest | 65 | 59 | +6 |
| 216473 | 160 | Gather | Rest | 27 | 33 | −6 |
| 216470 | 169 | Gather | Rest | 74 | 69 | +5 |
| 216681 | 115 | Gather | Rest | 130 | 124 | +6 |
| 215917 | 381 | Gather | Rest | 125 | 119 | +6 |

All 22 focal transitions ended alive. Paired health and numbers of
world births agreed in all cases. None of the focal agents paid a
parent debit on that tick. UID 216473 gathered harmful food and lost
five units plus the action cost. The selected longest match, UID
215917, would have made a positive story by itself. Keeping every
other case changed that interpretation.

[Per-fork records](data/payoffs.csv) contain realized intake, fees,
pre-mating energy, final energy and health. Both builds also reproduced
the entire original choice transcript and every donation. Verify the
saved ledgers with the first command and rebuild the worlds with the
second.

```sh
python3 -BS -m examples.research.duet.autopilot.lifetime.inheritance.payoff
python3 -BS -m examples.research.duet.autopilot.lifetime.inheritance.payoff --replay
```
