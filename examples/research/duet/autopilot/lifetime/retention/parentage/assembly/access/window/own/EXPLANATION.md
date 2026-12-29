# A one-unit change can grow for 200 updates

[First observations](README.md) · [Row tests](MECHANISM.md) · [Prediction](COUNTER.md) ·
[First differences](mechanism.json) · [Equation checks](counter.json)

The six individuals inherited a controller that can turn a small
difference in one balance reading into a large difference in a later
vote. There is a compact explanation for the 58 delayed one-unit
effects. The fourth row preserves a difference with alternating sign.
The fifth repeatedly adds it in phase. The accumulated difference
eventually changes which side of zero the fifth row occupies. Only
its sign is read when voting.

## Why exactly this decision?

At choice 202 of individual 176236, gather scored **419** and rest
**417**. The fifth row held +60. In each of 58 separate probes it
became negative. That added **192** to rest and changed no other
score. The 58 histories reached 11 different altered terminal states
but the same scores. Removing the fifth row's change alone restored
gather in every case. Inserting that change alone switched the
winner to rest. No other row did either. The longest period of
identical fifth-row values during a persisting difference was 54
updates, after lowering reading 19.

All 31 increases occurred at even-numbered updates and all 27
decreases at odd updates. Changing the same positions in the other
direction produced nine earlier action differences and 49 identical
action sequences to the end of observation. The two primary row
and parity predictions passed.

## Deriving the delay

Let E(t) be the balance after choice t. Use zero prehistory and
write Δ for a backward difference. Before the next choice, rows
one, two, three and six are E(t), ΔE(t), Δ²E(t) and ΔE(t).
The remaining two recurrences are

```text
D(t) = ΔE(t−2) − D(t−1)
F(t) = clip(−Δ²E(t−1) − D(t−1) − F(t−1))
```

The clip limits are −1,023 and +1,023. The other rows stayed
inside them on every tested path up to first divergence. This
reduction uses simultaneous updates. The previous second row
minus the previous third gives ΔE(t−2). Summing those increments
with alternating signs gives the fourth row D.

Change reading j by s. At lag h = t−j the change in D is zero
through lag one, s at lag two and 2s(−1)^h thereafter. Without
clipping, F changes by zero at lag zero and by

```text
s(2h−1)(−1)^h     for h ≥ 1
```

The first three differences are −s, 3s and −5s. Once the direct
input difference vanishes, each extra update reverses the sign and
adds two units of magnitude per unit of the original perturbation.
For choice 202, t is 201. Raising reading 170 by one gives h = 31,
so +60 falls by 61 and becomes −1. The opposite sign would move
it away from the boundary. Earlier physical decisions can still
change first.

To account for clipping, keep the difference between the corrected
and uncorrected fifth value from the preceding step. Subtract that
error from the factual **pre-clip** value plus the formula above,
then clip. This follows by subtraction of the two recurrences since
the coefficient on the preceding fifth value is −1. Recompute the
error at every step. The correction never uses an altered state
from the direct replay.

## Where the formula works

* Of 402 one-unit probes before choice 202 in this individual, 244
  changed an action sooner. Among the 158 that reached it, the
  uncorrected formula classified the fifth-row sign change exactly
  in 58 flips and 100 non-flips. One additional immediate change
  in the choice did not require a fifth-row sign flip. The formula
  missed the magnitude in 51 of the 58 delayed cases.
* Across all six histories the corrected formula agreed with every
  state and all seven scores at 336,849 checked positions from
  3,846 probes, including 938 unchanged controls. Without correction
  there were 1,906 sign errors across those positions. For the
  original 295-update example, the factual fifth value was −445.
  The unrestricted estimate gave +3,089. The actual value was +35.
* Of 1,653 pairs of effective edits, 1,652 first changed choice
  202 and one changed choice 112. Doubling a single edit changed
  choice 202 in 55 cases. The other three first changed choice
  80, 107 or 112. The predicted earlier interaction was present.

This mechanism is specific to one recurrent controller and its
recorded conditions. It demonstrates sensitivity to old information.
The alternating sum does not identify a particular past event or
show that the controller learned an association. Its unbounded
formula is conditional on reaching the choice and on the stated
row limits. Do not apply it to the separate GPU controller.

## Verify

Use the [private replay directories](README.md) for the six carriers.

```sh
m=examples.research.duet.autopilot.lifetime.retention.parentage.assembly.access.window.own
python3 -BS -m unittest "$m.test_mechanism"
python3 -BS -m "$m.mechanism" --work "$work" --observations "$observations"
python3 -BS -m "$m.counter" --work "$work" --observations "$observations"
```
