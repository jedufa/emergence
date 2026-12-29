# What breaks when food changes for another reason?

[Clean model](README.md) · [Analytical plan](EDGES.md) ·
[All transition comparisons](edges.json) · [Baseline fractions](results.json)

**At fair resampling, even 83.3% accuracy across all signed choices
can conceal chance performance on the first choice after a gap.**
Measure that first choice separately.

## Which changes are identifiable?

Let m be the guess immediately after a meal, with 1 meaning reversal.
Between that meal and the next, let k count distinct gaps, rⱼ indicate
what actually happened at each and z indicate an odd number of
unrelated sign changes. The switching control's next guess is

```text
m XOR ((k modulo 2) AND m) XOR r₁ XOR … XOR rₖ XOR z
```

The sign is correct just after each meal. The current guess predicts
its change. A discrepancy at the next harvest switches the guess.
[Induction over intervening events](proof.py) verifies the formula
on a finite graph, including arbitrary rests, unrelated changes and
extra blanks for the run-aware control.

One clean intervening gap is sufficient to identify its rule. Two
different rules over two gaps leave the same evidence in either order.
An unrelated change with no gap can also fool the switching control.
If a regime eventually stops changing, the next pair of meals spanning
an odd number of gaps entirely inside that regime restores accuracy,
provided there are no other disturbances.

[The ideal observer](rules.py) keeps exact probabilities over the four
possible sign and rule combinations. Only an actual harvest reveals
which sign paid. At a signed offer, prefer gathering for immediate
accuracy if the posterior chance of good food exceeds half. For
immediate energy the threshold is 9/16, since gathering instead of
resting yields +7 or −9. Giving up an uncertain meal can lose valuable
information. These are one-choice thresholds.

In a fixed regime, an independent extra sign flip with probability p
on each of n signed steps since the prior meal gives an even number
of such errors with probability (1 + (1 − 2p)ⁿ)/2. This is the reliability
of a comparison spanning an odd number of gaps. Even gap counts give
no information about a fixed regime. With changing rules the observer
instead propagates the joint probabilities, switching the rule with
probability q just before applying the gap.

## Stationary comparison

For each signed offer choose either cue independently and fairly.
With probability h = 1/5 it is followed by one blank. A personal
regime changes with probability q at that blank. Unrelated flips
occur independently just before signed offers after the first.
Every tick costs one. Gathering costs one more and adds or removes
eight. The calculation excludes reproduction, death, age, censoring
and the transient cost of acquiring a preference.

The fixed rival corrects a bad harvest but always keeps its current
sign at gaps. Always reversing gives the same average with fair initial
worlds. The four-state control also revises its hypothesis after every
harmful meal. A separate eight-state control records whether an odd
number of gaps has occurred since the last meal or birth. Only an odd
count permits a harmful meal to change its hypothesis. Every meal
still corrects the preference. This precaution can hurt when the
actual rule changes during an even count of gaps.

| Extra flip p | Rule change q | Fixed, first return | Four, first return | Eight, first return | Four, all signed |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 57.14% | 100% | 100% | 100% |
| 0 | 1/16 | 56.23% | 92.68% | 92.03% | 97.56% |
| 0 | 1/2 | 50% | 50% | 50% | 83.33% |
| 1/32 | 0 | 55.75% | 81.69% | 88.72% | 90.14% |
| 1/32 | 1/16 | 55.02% | 77.30% | 82.60% | 88.73% |
| 1/32 | 1/2 | 50% | 50% | 50% | 80% |

At q = 1/2 the new rule is a fair coin independent of prior observations.
No controller can predict the first return above chance without an
additional signal. The eight-state [certificate](parity.py) exhibits
eight reachable contexts after signed choices. Different preferences
differ immediately. Different guesses differ after a blank. Different
parities differ after a harmful meal and a blank. A question mark in
the certificate probes negative scent. Eight states are necessary for
this exact response to arbitrary outcomes. The bound concerns this
policy only. It does not show that eight states are optimal for noise.

### Calculation

Write X and Y as +1 for a matching sign and matching rule respectively,
and −1 for a mismatch, just before a signed offer. Let A be signed
accuracy. The mean sign match just after that offer is A because the
cell gathers with probability one half. For the switching rule, a
harmful meal reverses both matches, so their product survives every
signed action unchanged. For the fixed rival the mean product halves
because the hidden rule is marginally fair.

Set t = 1 − 2p and r = 1 − 2q. Write K for the mean product just
before a signed offer and u = 1 for switching or 1/2 for the fixed rival.
A gap turns the product into the post-meal sign match before unrelated
flips. At stationarity,

```text
K = t [(1 − h) u K + h A]
2A − 1 = t [(1 − h) A + h r u K]
First-return accuracy = (1 + t r u K) / 2
Net energy per tick = (8 A − 11/2 − h) / (1 + h)
```

In particular the switching rule gives A = 1/(1 + 2 h q) at p = 0.
[The exact calculation](rates.py) separately builds a Markov chain
from the actual control transitions. It checks that hidden sign and rule
labels collapse consistently into relative errors, solves for the
stationary distribution with rational numbers and requires agreement
with both closed forms.

## What rare losses change

For a stable initial guess and negative initial preference, two
harmful transitions are unreachable under the fixed, noise-free law.
[All 16 completions](edges.py) use identical actions and differ only
in those destinations. With a slowly switching rule and no extra noise,
the full rule earned **1.754065 energy per tick**, above the other 15.
The closest earned 1.720265. The two critical transitions together occur
once per 164 signed offers on average in the full rule. The forecast
held. A rate advantage in this idealization cannot establish the cause
of a mutation spreading in a finite population.

| p | q | Full minus best other, energy per tick | Tied with full | Better than full |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 15 | 0 |
| 0 | 1/16 | +0.033800 | 0 | 0 |
| 0 | 1/2 | 0 | 3 | 0 |
| 1/32 | 0 | −0.004473 | 1 | 1 |
| 1/32 | 1/16 | +0.010355 | 0 | 0 |
| 1/32 | 1/2 | 0 | 3 | 0 |

Rows in the evidence name the destinations after losses on positive
food in the stable and reversing states, in that order. State numbers
0, 1, 2 and 3 mean stable negative, stable positive, reversing negative
and reversing positive. The full rule is 20. The closest slow rival
is 00. At p = 1/32 and q = 0 it outperforms 20. The calculation keeps
all 16 combinations of internal state, true sign and true rule. It
forces equal stationary weight on the two fixed rules at q = 0.
The exposure field is per signed offer. A second calculation works
backwards from every destination without the packed code and checks
all probability balances and both accuracy and energy. At p = q = 0,
each pair of signed offers has probability 1/20 of a gather, a gap
and a gather. Disjoint pairs eventually identify the rule with
probability one in this model without deaths.
