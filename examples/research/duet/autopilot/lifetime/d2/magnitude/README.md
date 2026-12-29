# Can the full private values distinguish both gaps?

29 December 2026 · [Plan](PLAN.md) · [Failure analysis](../path/README.md) ·
[Detached assay](../../association/README.md) · [Receipt](results.json)

**No single weighted sum of the hidden values can give all 16
answers correctly for any archived controller.** Most controllers
gave the same raw vector to questions with conflicting targets.
For the remaining 280 controller and cue-set combinations, exact
integer certificates exclude every strict affine classifier, even
one fitted with the answers available.

| Individuals with no opposed collision | Repeated levels | Ordered cues |
|---|---:|---:|
| Gap six | 1 | 287 |
| Gap seven | 2 | 281 |
| Both gaps considered separately | 1 | 279 |
| All 16 questions pooled | 1 | 279 |
| All 16 using signs only | 0 | 0 |

The single level case came from one origin. The 279 ordered-cue
cases came from 51. These cohorts may overlap. Pooling introduced
zero additional collisions among the controllers passing both gaps
individually. That prediction failed.

Neither inherited seven-action variant passed, as predicted. The
single-row search and the unrestricted affine fit also gave zero
passes. The prediction of a fitted solution failed. No fitted rules
qualified for transfer, so the transfer prediction was untested.
The zeros in those receipt fields have a denominator of zero.

A deterministic lookup could memorize the required labels in the
280 cases with no opposed collisions. Linear separation asks more.
These results leave nonlinear classifiers and different state
updates open.

## What is held fixed?

Each archive member starts with its actual private state and two
strands. Four input histories cross cue order and outcome order.
After six or seven neutral readings, each history supplies two separate
questions. A perfect result requires all eight correct answers at both
gaps from one rule. The rule sees only the final hidden vector and,
for the inherited readouts, the same fixed ordinary scores throughout.
An identical vector requiring opposite answers precludes a pass for
any deterministic rule on that vector. Identical vectors requiring
the same answer are allowed.

All 34,215 eligible controllers from 128 origins receive both cue sets.
The other 384 of 512 assigned origins were extinct before sampling.
Their ability is unknown. Gaps, cue sets, questions and related
individuals do not supply independent origin replications.

## Readouts

The unmodified controller uses the signs of its hidden values. Two
variants retain all seven action scores, the ordinary contribution
and the inherited motor weights. One substitutes each value divided
by 48, using an exact integer rescaling. The other silences values
whose absolute magnitude is at most a common threshold. It tests zero
and every observed magnitude. Those are all distinct regimes because
an integer threshold between successive magnitudes changes no vote.
The smallest passing threshold is selected. Every required winner must
beat every other action strictly.

The two fitted alternatives compare only gather and rest. One tests
each row in order, in both orientations, placing its cutoff halfway
between the closest opposite classes. The other allows any weighted
sum of all raw values plus a constant. These are investigator-fitted
binary rules. They receive the desired answers during fitting. They
are distinct from the original seven-way decision.

## Exact verification

Write y as +1 for gather and −1 for rest, and append a constant 1 to
the state x. A separator must have a strictly positive dot product
with every signed vector yx. To exclude every separator it suffices to
give nonnegative weights on the signed vectors, at least one positive,
whose sum of weighted vectors is zero. A strict separator would make
the dot product with this zero vector positive, a contradiction.

The [solver](separator.py) uses a rational phase-one simplex with
Bland's rule. It seeks a cancellation of total mass one. At zero
artificial mass the basic solution supplies the cancellation. Otherwise
the dual multipliers on the signed-coordinate constraints supply a
separator. Both certificates are scaled to integers. A separate
integer verifier checks every strict margin or the two class totals
coordinate by coordinate, including their masses. No numerical
tolerance determines feasibility.

Fitting uses outcomes 12 and 84 at gaps six and seven. Frozen successes
are evaluated on gaps five and eight with those outcomes, and
separately on outcomes 24 and 72 at gaps six and seven. The neutral
reading stays 48. A failed transfer describes the selected rule.
A successful fit describes this finite diagnostic. Neither establishes
an inherited learning mechanism or a benefit in the world.

## Reproduce

The first command checks counts and prior results. Full replay
reconstructs the original classifications, checks the two historical
readers, fits the alternatives and verifies certificates. Only
aggregates and digests are retained.

```sh
m=examples.research.duet.autopilot.lifetime.d2.magnitude
python3 -BS -m "$m.run"
python3 -BS -m unittest "$m.test_magnitude"
python3 -BS -m "$m.run" --replay
```
