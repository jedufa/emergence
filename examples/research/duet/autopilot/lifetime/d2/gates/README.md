# Two signed products suffice in a small artificial circuit

[Plan](PLAN.md) · [Code](circuit.py) · [Full results](results.json) ·
[Interrupted task](../ternary/README.md) · [Physical comparison](../interrupt/README.md)

Across **177,147 circuits**, sixteen equaled the best lookup table
on the same training ledger. Their four encodings differ on inputs
the optimal policy cannot encounter. All earn +1,981 on 2,694
training decisions and +10,487 on the previous 12-blank schedule.
There are 16,352 distinct encoded tables among all circuits. The
design was informed by the previous task. No new environments or
evolutionary origins are implied.

## A minimal mechanism

Let h be the current sign, initially −1, x the scent sign, possibly
zero, and g equal +1 if the last action increased energy, −1 otherwise.
At choice, gather if **−hx > 0**. Following the outcome, set h to
**sign(−xg)** unless x is zero, in which case retain h. The update
uses the scent of the choice just made. Neither the decision nor
the subsequent update sees the hidden food mapping.

Only two of eleven coefficients are nonzero. Starting from blank,
enable the update product first. The state changes, the controller
still rests, and energy is unchanged. Enable the action product
next and training net rises from −2,694 to +1,981. This path was
identified by reverse graph search. The probability calculation
below accounts for every available proposal.

All sixteen top circuits use the rest tie at zero scent. Fifteen
also use at least one update tie on a locally attainable input.
A separate **post hoc** construction removes both types of tie
by allowing coefficients of magnitude two. Use action score
−1 − 2hx and update score h − 2xg. Both are always odd. On a
nonzero cue the product dominates the offset. At zero scent the
sign is retained and the controller rests. The [test](test_gates.py)
checks all local cases. This construction lies outside the enumerated
ternary space.

## Where the interaction is needed

| Effective family | Best training net | Fewest active terms | Net at 12 blanks |
|---|---:|---:|---:|
| All | +1,981 | 2 | +10,487 |
| No action product | −1,786 | 7 | −21,713 |
| No products in the update | −687 | 4 | −12,036 |
| No products anywhere | −1,963 | 6 | −21,915 |
| No cue in update | −1,724 | 2 | −19,125 |
| No gain in update | −2,694 | 0 | −27,648 |
| Remove only hx in update | +1,981 | 2 | +10,487 |
| Remove only hg in update | +1,981 | 2 | +10,487 |
| Remove only xg in update | +1,981 | 4 | +10,487 |

Both a conditional action and **some** nonlinear update were needed
to reach the optimum in this family. No single update product was
indispensable. Equal addresses do not imply equal numbers of distinct
behaviors. The recorded counts separate neutral copies from effective
coefficients.

## How often does a random edit process find the optimum?

A finite transition matrix starts at blank or at uniformly sampled
coefficients. At each step draw one coefficient and ±1 uniformly.
Reject out-of-range edits and losses. Accept every strict improvement
and a fixed fraction of ties. Each circuit is judged by the same
training return, without evolution of the environment. The calculation
propagates probability through every state using double precision.
A separate implementation checks the first four proposals from blank.
No sampled lineages or local W32 populations are used.

| Start and neutral policy | At best after 4,096 | Positive net | Mean net |
|---|---:|---:|---:|
| Blank, none | 0% | 0% | −2,694 |
| Blank, one in eight | 30.25% | 66.21% | +850.23 |
| Blank, every neutral edit | 27.17% | 62.47% | +747.96 |
| Uniform, every neutral edit | 23.28% | 56.69% | +532.26 |
| Blank, every neutral edit, wiring price | 0% | 0% | −2,694 |

These probabilities depend on proposal count, encoding and the
ledger. The one-in-eight rate trails full acceptance at 256 steps.
There is no general optimum for accepting neutral changes here.
A cost of one unit per active term per 32 decisions makes every
first edit from blank costly, even though a finished circuit can
pay that price. The price affects ranking only. In this ledger
one extra **fixed** unit per decision preserves ranking but turns
the best net into −713. The [native fee study](../debit/PLAN.md)
addresses different costs and real survival in disposable copies.

Run `python3 -BS -m examples.research.duet.autopilot.lifetime.d2.gates.run`
with C++17 to recompile the full training and transition calculations
and check the saved probabilities to nine decimal places. The full
readout is a hypothetical controller. Current W32 does not expose
these products, and the edit process is separate from W32 mutation.
