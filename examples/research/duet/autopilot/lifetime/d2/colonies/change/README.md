# When does evolution favor changing a preference?

[Study plan](PLAN.md) · [Every population](pools.csv) · [Results](results.json) · [Independent reset test](reset/README.md) · [A second bit](../extra/README.md)

A food cue can become unreliable while food is absent. In 512 fresh
founder pools we varied whether the paying scent reversed across that
pause. A separate small chance of change between offers remained in
all worlds. We sampled one survivor uniformly per occupied population.
An extinction counts as a miss. An exact match means the choices agree
for every reachable history, including histories longer than a life.

## The length of the pause changes which behavior works

With mutation and three blank ticks, **143 of 512** stable populations
yielded a draw that kept its preference and zero yielded a draw that
switched on each blank. When the paying scent reversed once, the
counts were zero and **90 of 512**. In 125 and 71 cases respectively,
none of the 256 founders had that behavior. Both strategies change
preference after a harmful harvest. Neither sees the hidden paying sign.

Switching on every blank works for three blanks. After two or four,
the second switch undoes the first. With these even pauses, **zero**
of 512 reversing populations yielded the switching strategy. All three
planned directional tests passed after adjustment for three comparisons.
See the paired counts and probabilities in the results file.

| Pause and food | Mutation | Extinct | Preserve | Switch each blank | Other living draw |
|---|---|---:|---:|---:|---:|
| Three, stable | Off | 307 | 25 | 0 | 180 |
| Three, stable | On | 337 | 143 | 0 | 32 |
| Three, reversed | Off | 408 | 0 | 23 | 81 |
| Three, reversed | On | 409 | 0 | 90 | 13 |
| Two or four, stable | Off | 260 | 23 | 21 | 208 |
| Two or four, stable | On | 285 | 97 | 82 | 48 |
| Two or four, reversed | Off | 449 | 0 | 0 | 63 |
| Two or four, reversed | On | 449 | 0 | 0 | 63 |

An even gap without a reversal allows both rules to produce identical
actions on the experienced food schedule. Detached tests can separate
them. The absence of either rule among the 63 surviving draws in the
reversing arm led to a new test. A cell can also forget, returning to
the same initial preference at every pause. This [reset](reset/README.md)
was sampled in **50 of 512** new reversing populations and **13 of 512**
new stable ones. All four reset variants showed the same direction of
change in deaths under an edit that replaced resetting with retention.
Reset helped in reversing worlds and hurt in stable worlds.

The experiments change which inherited rule works. They do not show
that a single animal discovers whether it inhabits a reversing world.
The [next experiment](../extra/README.md) tests the missing capability
of switching once regardless of how long the interruption lasts.

## Reproduction

From the repository root, the first run reads the archived ledger.
The second compares two implementations of the hidden change before
writing a fresh ledger. In the results, the first digit indexes the
four rows of environments in the order above. The second enables
mutation when it is one.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.change
q=examples/research/duet/autopilot/lifetime/d2/colonies/change
work=$(mktemp -d)
python3 -BS -m "$m.run" > "$work/results.json"
cmp "$work/results.json" "$q/results.json"
python3 -BS -m "$m.run" --generate "$work/pools.csv"
cmp "$work/pools.csv" "$q/pools.csv"
python3 -BS -m unittest "$m.test_change"
```
