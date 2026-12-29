# What an action histogram hides

The [discovery reader](discovery.py) compares literal action sequences in
four selected subjects from the [historical CPU pilot](../autopilot/lifetime/ecology).
Pooling the two starting polarities and five stock settings for each origin
gives **identical three-action counts** in the switched and steady copies.
The decisions at the same time still differ in two origins.

| Origin | Stock | Common decisions per polarity | Absolute ticks with different choices in both polarities |
|---:|---:|---:|---|
| 1728100371 | 32 | 21 | 57622, 57623, 57632, 57633 |
| 1728310133 | 64 | 32 | 57643, 57644, 57647, 57651, 57655 |

In each case reversing the starting polarity exchanges the two observed
sequences exactly across the common interval. This explains the cancellation.
Current energy, health, position or other observations may suffice to
produce the difference. Compare the inputs at the first differing tick
before interpreting subsequent changes. No learning or adaptive value
follows from an unusual sequence.

## Reproduce the comparison

From the repository root, use either report form.

```sh
python3 -BS -m examples.research.duet.eimf discovery
python3 -BS -m examples.research.duet.eimf discovery --json
```

The reader checks the [realized study](realized.py) summary digests,
five archived receipt files and source assignments. The existing archive
audit checks consistency of the full traces, including the outcome ledger
and sham agreement. Pattern detection uses only recorded action IDs,
the scheduled interval and identifying coordinates. It uses no target
action, reward, fitted model or ranking of individuals. It launches no
simulation and affects no evolutionary decision.

1. Pair the same UID, stock and starting polarity under the switched and
   steady schedules. Require identical pre-switch actions. Use the middle
   interval only, from the first scheduled switch to just before the second.
2. Keep the common prefix of recorded decisions in this interval, including
   a final action if recorded. Drop any unmatched suffix from the comparison.
   The JSON `pairs` retain the planned length, both observed lengths, the
   shared action strings and the absolute ticks of all disagreements.
3. Require six shared decisions for pattern analysis so both copies have
   room for two disjoint triplets. This retrospective rule supports 25 of
   40 pairings. One origin supplies just one supported pairing. Differential
   survival limits what these comparisons can show.
4. Slide a three-action window by one decision at a time inside each
   supported interval. A pattern repeats when the same three action IDs
   occur twice without overlap in one copy. Never join separate copies.
   The JSON `patterns` lists distinct supporting origins for each arm and
   for repetition within either arm. `subjects` includes the counts, set
   intersection and union per origin.

The 18 disagreements across 617 paired decisions affect 38 of 567 matched
windows. Adjacent windows overlap. Opposite polarities can mirror each other,
and different stocks can generate identical traces. All these observations
remain nested under four origins. The recurring patterns shared by two or
more origins include long runs and simple alternation. Independent invention,
population prevalence and novelty outside this pilot remain unassessed.

## Mixed review

Give reviewers just `review.blind_draw` and the corresponding evidence.
Each item identifies origin, UID, stock, polarity and absolute window start.
The draw mixes all 38 changed windows with 12 unchanged windows from
patterns observed in one origin and 44 from patterns shared across origins.
The latter two draws take 10% rounded up separately per origin and group.

The reader uses the canonical [record digest](records.py) of the version,
purpose and identity to sample without replacement, then independently
orders the mixed list using a second purpose. The `sample` and `mix`
purposes keep selection deterministic. Keep `review.strata` separate during
review. This hides the assigned reason until inspection, although reviewers
may infer it from the observations. These retrospective examples generate
hypotheses and provide no calibrated significance threshold.
