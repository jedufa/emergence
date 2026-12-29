# Exact amplitude boundary for the two-link construction

[Results](README.md) · [Original derivation](../represent/DESIGN.md) · [Formula](probe.py)

Use the same notation as the earlier construction. The first cue
is (48−as, 48+as). Its consequence is 48+dh. The question is
(48−aq, 48+aq). Each sign s, h and q is ±1. The target gather
vote has sign shq. The history includes the complementary cue and
outcome. Let primes denote previous values. The only modified rows
are E=C′+A′ and F=D′+A′.

## Exactly what reaches the readout

Define Z by C=A+Z, D=A−Z. From A=u−A′, B=A′+B′ and Z=B′−Z′ it
follows that Z at t equals Z at t−2 plus A at t−2. The even A
values at steps 2, 4 and 6 are 2as, 2as−dh and −dh. At step 7 A
is 48. Subsequent neutral input alternates A between 0 and 48.
Write z=4as−2dh and w=336−z. Thus Z at 14 and 16 is z, and at
15 it is w. The final rows follow.

| Gap | A | B | C and D | E and F |
|---|---:|---:|---|---|
| 6 | 48+2aq | 336−aq | A±w | −2aq±z |
| 7 | 2aq | 384−aq | A±z | 2(48−aq)±w |

For the earlier design the delayed center in each E,F entry is
halved. For one added link, double only the corresponding row's
original center. The signed gather vote in units of 96 is

    1 − 2 sign(A) + 2 [sign(C) + sign(D)] − 2 [sign(E) + sign(F)].

B supplies the 1. Its value is positive. Rest receives the negative
vote. All other scores vanish. The vote is odd, ruling out final ties
even when an individual row is zero.

No clipping enters these formulas on the 1–47 grid. Direct substitution
gives |A| ≤ 189 through the seventh update and ≤ 142 thereafter. B
sums at most eight alternate readings, hence is at most 760. The
partial sums of A on each parity give |Z| ≤ 618 throughout. Thus even
the doubled delayed values are bounded by 2×189+618 = 996.

## Why all three restrictions are necessary

1. If a < 24, take gap six with s = −1, h = +1 and q = −1.
   Then z = −4a−2d. The current signs cancel, as do the delayed
   signs. A is positive, giving a negative vote where a positive
   one is required.
2. With a ≥ 24, take gap seven with s = h = q = −1. If d ≤ a,
   then z = −4a+2d ≤ −2a. A is negative. The delayed signs cancel.
   The current sign sum is 0 or −1. The vote is positive but
   the target is negative. This includes d = a.
3. With a ≥ 24 and d > a, take gap seven with s = +1, h = q = −1.
   Now z = 4a+2d, and the current signs cancel. E is positive.
   F = 6a+2d−240. If 3a+d exceeds 120 the delayed signs are both
   positive. The vote is −1 where a positive vote is needed.
   At equality F is zero and the vote is +1.

## Sufficiency

Suppose 24 ≤ a < d and 3a+d ≤ 120. Then w ≥ 96+2a.
If s=h, |z| = 4a−2d < 2a and is positive on this grid.
Otherwise |z| = 4a+2d > 2a.

* At gap six C and D cancel. For s=h, E and F both have sign
  −q. For s different from h, they cancel. A is positive at q=+1
  and nonpositive at q=−1. The vote therefore has sign shq.
* At gap seven A has sign q. For s=h, C and D have sign q.
  Otherwise they cancel. E is positive and F is nonpositive.
  The only zero F occurs at the boundary with s=+1, h=q=−1,
  already checked above. In every case the vote has sign shq.

The derivation applies to a fixed scalar protocol with the same
nonlinearity, initial state and gains. It gives no claim about
other cue encodings, changed timing or a sequence of live actions.
