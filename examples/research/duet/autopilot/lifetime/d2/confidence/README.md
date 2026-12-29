# A second level of confidence helps filter noise and slows reversal

29 December 2026 · [Plan](PLAN.md) · [Frozen choices](selected.json) ·
[Exact optima and transfers](results.json) · [Native test](../noisy/PLAN.md) ·
[Unannounced random switches](../oracle/PLAN.md)

One in eight harvests gives the opposite outcome from the usual
relationship. The earlier rule reverses its preference immediately
after a disappointing gather. The best four-state rule can tolerate
one such loss after a gain. It takes two unsuccessful **gathers** in
a row to reverse a strong preference. Rests in between do nothing.

## What did extra state buy?

Selection maximized expected net energy over three phases of 32
offers each. Accuracy tracks the hidden relationship even on trials
where a harvest would be misleading. The final two columns cover
the first 16 choices after each unannounced reversal.

| Controller | Codes | Ties | Energy | Overall | First reversal | Second reversal |
|---|---:|---:|---:|---:|---:|---:|
| Unrestricted two-state | 4,096 | 8 | +1.125 | 83.59% | 78.13% | 78.13% |
| One strength per sign | 4 | 1 | +1.125 | 83.59% | 78.13% | 78.13% |
| Two strengths | 256 | 1 | +14.809 | 86.76% | 69.19% | 69.19% |
| Three strengths | 46,656 | 2 | +15.844 | 87.00% | 71.85% | 71.85% |

Both predictions passed. The second level gained 13.684 units and
the third another 1.036. The first gain could pay for approximately 0.14254
extra units per offer. **Both reversal windows got
worse.** With two strengths the overall accuracy advantage was only
3.17 percentage points. Neither the win on energy nor the larger
internal state establishes the proposed ten-point learning milestone.

The two-strength table matches the simple saturating counter exactly.
Start weak. A gain selects strong. A strong loss weakens without
switching signs. A weak loss switches signs and stays weak.
Collapsing the magnitude after each decision restores the one-level
behavior, including every transfer law. The third level was used
differently. Its numerical label does not mean greater certainty.
A loss in state 2 leads to state 3. From 3 a gain returns to 1,
a loss switches sign and returns to 1. In contrast, the three-level
saturating counter lost 4.764 units in training.

## Where the result changes

Here the noise rate remains one in eight and each sequence has two
reversals. Different lengths imply different numbers of paid offers.
Compare within a row. All entries use the original frozen rules.

| Offers per phase | One strength | Two strengths | Three strengths |
|---:|---:|---:|---:|
| 8 | −12.27 | −24.43 | −23.19 |
| 16 | −7.87 | −16.13 | −12.88 |
| 20 | −5.62 | −8.74 | −5.79 |
| 32 | +1.13 | +14.81 | +15.84 |
| 64 | +19.12 | +78.16 | +73.63 |

The 20-offer row provides a warning for the separate living assay.
The native prediction of an advantage was fixed before these values
were available. Its balanced offers, actual physical charges and
realized errors differ from this expectation. Keep the prediction.

At 32 offers per phase, no noise favors rapid switching by 24 units.
At one quarter noise the two-level policy loses less than the one-level
policy, while both lose energy. At one half noise all signed rules
lose 144. Always resting loses 96. This benchmark restricts the signed
controller to choosing one acceptable cue and cannot certify a global
optimum over all actions. The unrestricted two-state comparator was
also frozen after selection at the original training law.

## Checks

The [selector](model.py) uses the sign relative to the hidden target
to propagate probability mass. Each step multiplies the denominator
by twice the noise denominator. Reversing the sign of the state at a
boundary changes coordinates only. The controller receives no such
signal. A second recursion explicitly branches over cue, noise and
initial target in fixed coordinates. Every reported signed total
must agree exactly. Numerical tables round to nine decimals, with
unrounded fractions for training. The [tests](test_confidence.py)
also enumerate short histories and every four-state table on a
different distribution.

From the checkout root run
`python3 -BS -m examples.research.duet.autopilot.lifetime.d2.confidence.run`.
This recomputes all rankings and checks the frozen files. These are
designed state machines selected by calculation. No living population
evolved their weights. The inherited transition table never changes
within a life. The state can be read as an acquired preference or a
small register. This comparison cannot identify synaptic plasticity.
