# Common components rarely met

29 December 2026 · [Plan](PLAN.md) · [Evidence](results.json) ·
[Parental baseline](../CONTACTS.md) · [Population](../README.md)

During the longest gap, two parts of the missing controller appeared
on neighboring sites **2,301 times**. Permuting labels among occupied
sites at each tick gives an expectation of **219,023.7**. The count was
95 times below that reference. Even with repeated contacts, only
**four births** had parents who could supply the missing pair. The
fourth did. Both registered predictions passed in this selected case.

## All stages on the original history

Count a pair at every tick when it meets a condition. Two neighbors
can stay together for many ticks. These are repeated observations.
The first two conditions after adjacency overlap. Resting and having
60 energy are both required of both individuals. Opposite means one
signed trait is negative and the other is nonnegative.

| Stage | Before first compatible birth | Gap through return | First tick in gap | Whole record |
|---|---:|---:|---:|---:|
| Adjacent | 224 | 2,301 | 59,925 | 65,091 |
| Opposite signs | 149 | 909 | 59,925 | 30,035 |
| Both ready | 36 | 520 | 59,925 | 11,979 |
| Ready and opposite | 3 | 112 | 59,935 | 3,199 |
| Mutual choices | 0 | 90 | 65,753 | 1,940 |
| Mutual with an empty site | 0 | 65 | 65,753 | 998 |
| Had a child together | 0 | 4 | 65,753 | 290 |
| Supplied the exact pair | 0 | 1 | 67,610 | 107 |

The first 5,828 ticks had three eligible encounters. All three failed
to become mutual choices. Later, 61 of 65 mutual choices with an empty
site received no child. Site contests and the global limit of 512
individuals both apply after a candidate site is found.

In the 7,686 ticks there were 41,687,719 possible unordered carrier
pair observations before considering distance. Placing everyone
uniformly on the 1,024 sites would put four of every 1,023 possible
partners next to each individual, or 163,001.8 adjacent observations
in expectation. To preserve the population shape use the tick's actual
number of occupied edges divided by all unordered pairs in its mating
census. The pre-contact expectation under this second reference was
122,246.1. The ten fixed bins for the whole record are in the evidence.
The third and fourth had no adjacency despite expectations of 12,604.5
and 20,810.5. Over the entire record the ratio shrinks to 6.95.

## Repeated absences in the same population

| Missing ticks | Gaps | Below occupied-site reference | At least tenfold below | Below after dropping longest |
|---|---:|---:|---:|---:|
| At least 1 | 436 | 262 | 108 | 261 of 435 |
| At least 56 | 304 | 206 | 94 | 205 of 303 |
| At least 305 | 115 | 98 | 57 | 97 of 114 |

These gaps are selected for eventual return and include only new pairs
with distinct components. Long gaps themselves select for missed
opportunities. The baselines keep counts and ignore spatial inheritance
and local feasibility. Neither is an alternative population history.
This calculation cannot establish deliberate avoidance, a causal effect
on persistence or an independent replication.

## Reproduce

Use the [two previous private archives](../../README.md#reproduce).
Keep mating records outside the checkout. The observer only reads the
historical state after action and mortality and before reproduction.
Both builds produced the same bytes across 14,400 ticks and 7,107,573
individual observations. An independent settlement calculation matched
all partner choices, parental identities, child identities and slots in
43,746 births. Direct edge enumeration matched the bit counts for the
selected pair on every tick.

```sh
m=examples.research.duet.autopilot.lifetime.retention.parentage.assembly.access.window.population.local
spatial=$(mktemp -d)
python3 -BS -m unittest "$m.test_native" "$m.test_run"
python3 -BS -m "$m.native" --work "$work" --membership "$observations" --observations "$spatial"
python3 -BS -m "$m.run" --work "$work" --observations "$observations" --spatial "$spatial"
```
