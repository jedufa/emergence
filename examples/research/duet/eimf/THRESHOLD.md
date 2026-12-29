# What blocks the middle-scent choice?

**No individual in the archived panel could express the required pair of
choices by changing private state alone at these five first-choice contexts.**
The result concerns the [conditional readout probe](../autopilot/lifetime/needs/THRESHOLD_PLAN.md).
The exercise uses earlier energy substitutions that may be physically
impossible. It gives no estimate of learning in living populations.

## What changed in the archived inputs?

The [historical CPU panel](../autopilot/lifetime/living/PLAN.md) has 512
assigned origins. Of these, 384 were already extinct and two lost the
drawn individual before entry. The 126 remaining individuals were observed
at absolute tick 57,600. Each contributes five previously recorded food
stocks, two perturbation sizes and 11 positions in the energy history.
One pair compares two histories, each queried separately at three current
scent values. Six independent score evaluations share the same present
context except for scent. No decision feeds the next probe.

| Observation | Individuals out of 126 |
|---|---:|
| At least one private row | 104 |
| Energy can reach at least one row by a nonzero path | 45 |
| Such a path reaches unequal motor weights | 40 |
| Private state differed on at least one comparison | 37 |
| At least one motor score differed | 15 |
| At least one winning action differed | 10 |
| Rest and gather exchanged places as winner at middle scent | 6 |
| Middle exchanged and both anchors held | 0 |

These are overlapping diagnostics, counted once per assigned origin.
A nonzero path can still be suppressed by cancellation or saturation.
Every history starts at the saved prefix. A wide comparison inserts 16 vs
128, a local comparison inserts one below vs one above the factual energy,
with a floor of one. Lag 1 is the last private input. Changing it while
keeping current energy fixed deliberately separates two normally coupled
channels. Lag 11 has ten subsequent common updates.

| Intact controller | Pairs | Any winner changed | Both anchors held | Middle exchanged |
|---|---:|---:|---:|---:|
| Abundant | 2,772 | 11 | 0 | 0 |
| Stock 8 | 2,772 | 49 | 39 | 0 |
| Stock 16 | 2,772 | 54 | 105 | 20 |
| Stock 32 | 2,772 | 58 | 39 | 5 |
| Stock 64 | 2,772 | 34 | 22 | 7 |
| All | 13,860 | 206 | 205 | 32 |

Only two of the 32 middle exchanges were local. None of the 32 preserved
the anchor choices. Removing self-links produced six middle exchanges and
zero joint successes in 13,860 pairs. Self-link removal is a diagnostic
intervention on each original prefix. All seven native actions competed.
Both histories must give opposing rest and gather choices at the two
extremes in the same orientation. The strict count additionally requires
a unique maximum for all six choices. An extreme-order reversal, a factual
replay mismatch, or an effect surviving beyond the acyclic bound aborts
the reduction.

## Why 117 individuals are excluded even if their present context changes

For any one individual, fix every other policy input across the two
histories. Let the score for gather minus the score for rest at scent x be

    D(x) = b + 96 k + w x

The sensory slope w and the base intercept b come from the inherited
policy and the current context. Only the integer k depends on the signs
of the private rows. The [living decision arithmetic](../autopilot/lifetime/ecology/run.py)
uses the prepayment energy bin and a fixed gain of 96 in this cohort.
Rest is action 0 and wins a tie with gather, action 5. For each history,
opposite anchor winners at −16 and +16 therefore require

    −16 |w| < b + 96 k ≤ 16 |w|

The middle contrast must be positive in one history and nonpositive in the
other. These two contrasts differ by at least 96. An interval of width
96 with one endpoint excluded cannot contain both. A tie at the anchor
where gather has to win is a failure. Requiring strict wins only narrows
the admissible interval. The other five actions can displace an endpoint
and cannot relax this necessary condition.

**117 individuals have |w| ≤ 3**, including 31 with zero slope. For these
individuals the obstruction holds at any matched context for the same
weights, gain, cues, sign readout and tie policy. Changes to physiology
or environmental observations *between* histories can move b and allow
behavior outside this bound.

The remaining nine individuals contribute 45 observed contexts. In 22,
the intercept modulo 96 excludes one required side of zero. In 21 more,
the motor weights cannot produce both necessary offsets even with every
private sign chosen independently. The final two fail when all seven
actions compete. Each context counts only at its first exclusion. A
surviving sign assignment would still need a realizable input history.
These last exclusions apply only to the observed contexts.

## What information is absent?

The [private recurrence](../autopilot/lifetime/ecology/run.py#L164-L172)
uses the previous state and resulting energy. Given identical initial
state, controller and full energy sequence, relabeling past scent alone
cannot change private state. This follows by induction on the update.
The reader compares two independent scalar implementations on the
recorded 11 inputs of every subject. This argument concerns private
storage only. Scent can alter actual decisions and thereby alter the
energy sequence or leave information elsewhere in the world.

## Read the evidence

From the repository root, use Python 3 with the standard library.

```python
from examples.research.duet.eimf import threshold

report = threshold.build(include_pairs=True)
print(threshold.markdown(report))
print(report["groups"])  # per stock, perturbation size and lag
print(report["pairs"][0])  # the two action triples and private offsets
```

The default summary retains every subject, per-context exclusion,
aggregation and a digest over all pairs. The optional full response
includes the three basal score vectors for each stock and every pair in
assignment, lag, contrast, self-link and stock order. Its pair digest uses
the [upstream JSON line encoding](../autopilot/lifetime/unselected/study.py).
The reconstructed 123,354 private updates match the archived input and
output digests in [history.json](../autopilot/lifetime/needs/data/history.json).
This is offline scalar reconstruction. It does not rebuild the native
controller or launch a world.

The built-in constructed example follows the frozen plan. A negative
self-link produces opposite signs after the two traces end at 50. With
scent weight seven, it preserves the anchors and changes the middle
choice. A fixed positive intercept fails. These are checks of the
measurement rule. Neither trace establishes physical reachability.
See the [motor interventions](COMPENSATION.md) for what changes under
direct adjustments to the score formula.
