# Keeping older state changed which individuals reproduced

[Roadmap D2 and D5](../../../../../../../ROADMAP.md#start-here) ·
[Plan](PLAN.md) · [Pivotal records](pivotal.csv) · [All denominators](summary.json)

One newborn, 173893, reached choice 39 in the archived population.
It rested, had a pre-birth balance of 61, became a parent and kept
46. Rebuilding its private state from just its last six balances on
the same physical tick made it gather instead. That left it with 65
but no child. Four children were born across the actual population
that tick and three on the copy. Neither decision was tied.

The reverse was more frequent. In the surviving archive, on the first
choice each individual's older state changed, **nine** individuals
became parents who otherwise would not have, and **23** missed an
immediate opportunity. Retaining older state is consequential. Its
net effect at those particular first decisions was unfavorable.

## First different choice per newborn under each comparison

Only the factual path continues. Each cell below counts cases where
the actual individual had an outcome its copy lacked, then cases
where the copy alone had that outcome. Counts use unique winners
on both sides. A first change involving a tie stays in the all-event
total and ends observation for that comparison.

| Archive | Change to the copy | First differences | Strict | Parent, actual / copy only | Alive, actual / copy only |
|---|---|---:|---:|---:|---:|
| Surviving | Rebuild from six readings | 2,448 | 2,440 | 9 / 23 | 29 / 27 |
| Surviving | Remove fifth-row rest vote | 4,932 | 4,886 | 71 / 5 | 78 / 8 |
| Surviving | Silence private scores | 43,200 | 43,109 | 241 / 65 | 96 / 6 |
| Other 16 | Rebuild from six readings | 311 | 310 | 1 / 2 | 1 / 12 |
| Other 16 | Remove fifth-row rest vote | 0 | 0 | 0 / 0 | 0 / 0 |
| Other 16 | Silence private scores | 998 | 979 | 6 / 17 | 4 / 11 |

All four directional existence predictions in the plan passed. The
additional enabling event occurred in 2936007318, the two additional
costs in 2936023911 and 2936189841. None of those populations survived
the challenge. No strict conclusion above changes sign if ties enter.

* The focal archive contributed 43,746 frozen births. Two were born
  too late to act. We observed 7,089,532 choices, including 43,259
  fatal decisions. The other archives contributed 5,092 births with
  658,944 choices and 5,092 deaths. The roster includes the archive
  with no frozen births. Entry residents were excluded.
* Of 2,440 strict six-reading changes, only 117 also changed when the
  fifth-row rest vote alone was removed on that decision. Silencing
  all private contributions changed 1,800. These interventions answer
  different questions and select different first events.
* Across those same 2,440 comparisons, actual pre-birth energy was
  higher in 938 and lower in 1,436, a signed sum of −1,686. Population
  birth counts increased in 26 and fell in 38, net −12. The focal
  parent count changed by −14. Changing one actor can also change the
  mating opportunities of others. These sums of single-tick differences
  are not the outcome of a joint intervention.
* Each native child initially receives 60 while its two parents each
  pay 30. The historical family settlement returns 15 per parent before
  the next observation. Both copies execute that same settlement. The
  parent flag comes from the actual birth events. A dead individual's
  slot can be reused by a newborn.

The six-reading comparison can change an internal clock as well as a
memory of an earlier observation. It measures the importance of the
starting state before those readings. The [single stale reading
study](../parentage/PLAN.md) controls for elapsed time. The three
comparisons cannot establish a lasting benefit, learning or selection
for memory. All are recurrent historical CPU observations. The GPU
study has a different controller and output.

## Reproduction

From the repository root set the external work directory to an empty
directory outside the checkout. Use the same historical sources and
toolchain as [transmission](../../transmission/README.md).

```sh
m=examples.research.duet.autopilot.lifetime.retention.consequence
python3 -BS -m "$m.native" --work "$work"
python3 -BS -m "$m.run" --work "$work"
python3 -BS -m unittest "$m.test_first"
```

Both builds matched archived frames, parent and transmission records
and each other on all 51,889 first differences. The copied control
matched the entire factual physical state on every challenge tick.
Of the first fifth-row changes, 155 strict cases also occurred in the
independently selected [activation sample](../activation/README.md).
Their identities, timing, unique winners, margins, parent and death
flags agreed. The CSV retains all first six-reading changes affecting
death or parenthood. The JSON includes every transcript digest. Per
outcome triples count positive cases, negative cases and the signed
sum of actual minus copy. An absent final balance is encoded as −32768.
