# Many more grandchildren, one long-lived world

The [prospective study](PLAN.md) at b1ffe4b kept all 1,024 new origins.
Every bare and free world saw a birth. All **7,638** bare-policy births
ended within a single generation. The median bare extinction time was
482 ticks, the maximum 824. Simply restoring the random policy draws
under the +100 overrides let a child become a parent in 786 worlds.
This was the only comparison to pass the ten-test rule.

## Paired decisions

Free starts with unforced action weights. One limits added width to one,
recent restricts accessible history from founding, short does so from
the shock, target substitutes the second reading and older substitutes
the third. Wins and losses exclude ties. Bounds are pointwise 95% Wilson
intervals for the first proportion in percent. P values are two-sided
exact paired results after adjustment across the table.

| Event, first vs second | Counts | 95% for first | Wins | Losses | Ties | Adjusted p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Birth by 2,400, free vs bare | 1024 / 1024 | 99.63–100 | 0 | 0 | 1,024 | 1 |
| Grandchild by 2,400, free vs bare | 786 / 0 | 74.07–79.24 | 786 | 0 | 238 | 4.91 × 10⁻²³⁶ |
| Alive at 2,400, free vs bare | 6 / 0 | 0.269–1.272 | 6 | 0 | 1,018 | 0.3125 |
| Alive at 57,600, free vs bare | 6 / 0 | 0.269–1.272 | 6 | 0 | 1,018 | 0.3125 |
| Alive at 72,000, free vs bare | 1 / 0 | 0.017–0.551 | 1 | 0 | 1,023 | 1 |
| Free vs one at 72,000 | 1 / 0 | 0.017–0.551 | 1 | 0 | 1,023 | 1 |
| Free vs recent at 72,000 | 1 / 0 | 0.017–0.551 | 1 | 0 | 1,023 | 1 |
| Free vs short at 72,000 | 1 / 0 | 0.017–0.551 | 1 | 0 | 1,023 | 1 |
| Free vs target at 72,000 | 1 / 0 | 0.017–0.551 | 1 | 0 | 1,023 | 1 |
| Older vs target at 72,000 | 2 / 0 | 0.054–0.709 | 2 | 0 | 1,022 | 1 |

All six free source populations survived at unchanged mild risk. With the
hard switch only index 484, seed 3003964463, persisted. Its first birth
came at step 6, the first wider child at 36, a grandchild at 68 and the
first path long enough to compare balances at 2,176. It finished with
512 agents after 224,334 births. The longest parental path was 937.
Of 15,460 final-window matched probes, 13,389 favored gathering only after
a gain and two only after a loss. The probe does not alter the trajectory.

The free, one and recent arms each had six living sources. All six free
sources had **smaller** mean width than their own silent controls. Over
the 3,072 agents, expressed width averaged 2.826 versus 4.079 silent.
In the sole surviving hard world, every final agent had a path of depth
at least two. Mean width was 4.248 versus 4.396 silent. Such comparisons
condition on establishment and are descriptive. A population can build
useful connections without becoming unusually large.

The selected [first case](../launch/RESULTS.md) was excluded. The new
case independently repeats the possibility of survival. Neither the
population-level memory criterion nor the selective timing criterion
passed here. In one world, seed 3000671681, altering the third balance
even rescued a population that died intact. Reproduction, using a past
observation and long-term survival are distinct outcomes.

## Replay the second example

This selection is retrospective. The command keeps one population alive
or extinct according to its own history, without any control branches.

```bash
python3 examples/research/duet/experience/unforced/study.py second.csv --one 484
```

Further tests ask what happens [with no initial memory loci](../empty/PLAN.md)
and [with every native founder byte preserved](../bias/PLAN.md).
