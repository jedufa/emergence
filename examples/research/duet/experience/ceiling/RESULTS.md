# Twelve units became reachable. Six readings usually sufficed.

The [exploratory follow-up](PLAN.md) at 1915ccf changed the cap on
the same 64 prepared alternating origins. At 57,600, all larger-cap
sources were alive, and the maximum observed width and connected depth
both reached **twelve**. Mean width rose from 4.465 to 5.278.
Under the higher ceiling 9,391 of 32,768 agents had more than six units.
Only 1,908 had an input-to-motor path deeper than six. The two silent
streams had 12,509 widths above six out of 65,536.

## Survival at 72,000

Intact ceiling twelve survived in 34 of 64 cases. One control used a
six-unit ceiling throughout. The others were copies of the twelve-unit
population at 57,600 with restricted history only at scoring.

| Control | Survived | Intact wins | Losses | Ties | Adjusted exact p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Six-unit ceiling | 40 | 4 | 10 | 50 | 0.7183 |
| Two balances, repeated | 0 | 34 | 0 | 30 | 4.66 × 10⁻¹⁰ |
| Six balances, repeated | 34 | 0 | 0 | 64 | 1 |
| Six balances, zero initialization | 36 | 0 | 2 | 62 | 1 |

Only access beyond two balances had a clear benefit. The old ceiling
changed which worlds persisted, even though the direction of the
average change was unresolved. There was no demonstrated advantage
of exceeding six accessible readings here. This leaves room for
differences too small for 64 pairs to resolve.

## Actual decision sensitivity

At the last mild boundary 9,005 agents had both width and age above six.
Repeating the sixth balance in place of all older ones changed 27 score
vectors and **three winning actions**. Starting from a zero state before
the six readings changed 38 actions. Two were changed by both methods.
Across the 28 intact boundaries the corresponding action counts were
18, 281 and seven among 132,716 eligible snapshots, occurring in 12, 25
and five distinct origins. A surviving agent can enter several snapshots.

These are scratch evaluations for the next tick. Across all actual
challenge decisions, repeat-six changed 358,648 score vectors out of
232,918,018, zero-six changed 7,063,449 of 246,507,022 and repeating
two changed 906,253 of 6,531,591. Counts include diverging histories.
They do not measure fitness or isolate a unique old balance.

The [seven-tick cue experiment](../seven/PLAN.md) tests the new capacity
where a supplied environmental signal is predictive beyond the old limit.
