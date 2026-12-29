# Do the fitted rules recognize new private vectors?

29 December 2026 · [Plan](PLAN.md) · [Frozen rules](../tree/README.md) ·
[Counts](scores.csv) · [Receipt](results.json)

**All 207 ordered-cue nearest-neighbor successes involved at least
one state absent from training.** In 156 of those cases from 41
origins, every one of the 32 changed questions reached an unseen
vector. The other 51 had a mixture. This rules out exact reuse as a
complete explanation. The prediction of some successes based entirely
on seen vectors failed.

## The earlier 32 changed questions

The 279 ordered-cue individuals with no opposed training collision
split into 194 with exclusively new vectors and 85 with a mixture.
No individual saw only training vectors across all 32 questions.
The tree passed for 119 of the 194 and 37 of the 85. Nearest neighbor
passed for 156 and 51 respectively. Both methods used all 279
individuals from 51 origins.

| Rule | Correct on repeats | Correct on new vectors | Perfect with only new vectors | Perfect with mixed vectors |
|---|---:|---:|---:|---:|
| Nearest neighbor | 652 / 699 | 7,954 / 8,229 | 156 | 51 |
| Tree | 652 / 699 | 7,546 / 8,229 | 119 | 37 |
| Quadratic | 5 / 5 | 78 / 91 | 0 | 0 |

Only three ordered-cue individuals admitted a strict quadratic fit.
The single repeated-level individual had nine repeats and 23 new
vectors. Neither its tree nor its nearest-neighbor rule passed any
complete comparison. It had no quadratic fit.

## Changing the cues and intervening readings

Of the 279 ordered-cue individuals, **196 passed both cue changes
with nearest neighbor and 138 with the tree**. These passes covered
45 and 38 origins respectively. All 32 vectors were new for 193 of
the nearest-neighbor passes and 137 of the tree passes. No rule
passed both filler changes. Some passed at one filler value, and
none of those passed at the other with the same rule.

| Ordered-cue comparison | Questions each | Nearest perfect | Tree perfect | Collision-free with training |
|---|---:|---:|---:|---:|
| Cues 18 and 78 | 16 | 206 | 144 | 265 |
| Cues 30 and 66 | 16 | 245 | 187 | 276 |
| Both cue changes | 32 | 196 | 138 | 263 |
| Filler 36 | 16 | 7 | 14 | 253 |
| Filler 60 | 16 | 7 | 13 | 249 |
| Both filler changes | 32 | 0 | 0 | 222 |
| Four joint changes | 64 | 0 | 0 | 206 |
| All eight new arms | 128 | 0 | 0 | 90 |
| All changes including earlier tests | 160 | 0 | 0 | 88 |

No quadratic passed a new arm. Both predictions of fewer perfect
nearest-neighbor scores on the new 128 and no perfect score on all
160 held. Even over all 160, 88 individuals from 22 origins retained
distinct states for all opposed labels including training. Reaching
that ceiling would require a rule beyond the frozen fits tested here.

Changing the filler perturbs both the interval between demonstrations
and every step of the gap. This comparison cannot say which interval
matters or whether an isolated disturbance would suffice.

## Design

We retain all 34,215 individuals from 128 origins. The 384 other
assigned origins went extinct before sampling. The fitted models
come from the earlier screen for no opposed targets on the same
raw vector across all 16 training questions. We keep all fitted
individuals regardless of their earlier transfer scores. The fit
and certificate digest must match the [earlier receipt](../tree/results.json).

Every comparison reuses that individual's own frozen binary rule
for that cue set. Exact reuse means every final hidden value equals
a training vector, ignoring the target. A question with a different
target on a seen vector still counts as seen and must fail. A new
vector can recur among the changed questions and counts as new on
every occurrence. None of the changed questions enters a fit.

The earlier 32 changed questions include 16 with changed timing
and 16 with changed outcomes. The next 128 consist of eight further
arms of 16 questions each. These retain outcomes 12 and 84 and gaps
six and seven. We change the cue values in both demonstrations and
questions together. The filler replaces every 48 between demonstrations
and throughout the gap. It stays fixed within an arm. The filler
itself can affect the private state.

| Cue values | Filler 48 | Filler 36 | Filler 60 |
|---|---|---|---|
| 24 and 72 | Original fit | Filler only | Filler only |
| 18 and 78 | Cue only | Both | Both |
| 30 and 66 | Cue only | Both | Both |

The [score table](scores.csv) includes each arm as low cue, high cue
and filler joined by underscores. Pooled comparisons require every
question across all named arms to pass for the same individual.
The suffixes `seen`, `mixed` and `new` on fit and perfect counts
mean that all, some or none of the changed questions returned to
training vectors. Question counts weight repeated vectors by their
frequency. Origin counts can overlap across groups. The collision-free
count is an upper bound among fitted individuals if all the changed
labels were supplied to a lookup table. Pooling checks conflicts
across the entire named set including training and across changed arms.

The results describe a frozen, externally fitted binary readout.
A vector can differ from training in one irrelevant row. Even a
perfect result on unseen vectors cannot establish an evolved learning
mechanism or a fitness benefit in the world.

## Reproduce

The first command checks the saved rows against their receipt and the
earlier results. Full replay recovers the original fitted models,
checks each state update and each complete new tape with a second
reader and reconstructs the counts. Reports retain only aggregates
and digests.

```sh
m=examples.research.duet.autopilot.lifetime.d2.novelty
python3 -BS -m "$m.run"
python3 -BS -m unittest "$m.test_novelty"
python3 -BS -m "$m.run" --replay
```
