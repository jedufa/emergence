# Finding and interpreting the level circuit

[Questions and results](README.md) · [Search](search.cpp) ·
[Reproducible calculations](run.py) · [Physical layout](../represent/DESIGN.md#physical-representation)

## How the search was organized

The earlier level prototype solved one gap. Its clipped values and
the large number of indistinguishable histories suggested looking
jointly at several signed readouts, including the early rows. Use
four ordered rows A to D. Each combines the input with previous
values of earlier rows and optionally its own previous value. Two
parallel terminals E and F may each read the input, all four early
rows and their own prior value. Neither reads the other. Every row
may vote at the motor.

Enumerate nonempty ternary source vectors with first nonzero
coefficient positive, then try self-links 0, −1 and +1. This gives
3 × 12 × 39 × 120 possible banks. For each, consider 363 possible
terminal rows. Retain the first representative of each vector of 16
final signs up to negation. A negative motor coefficient can reverse
the orientation. Consider unordered pairs with replacement, so a
sign vector can contribute twice.

Orient each sign by multiplying by the desired answer, +1 for gather
or −1 for rest. If two oriented four-row prefixes are opposites,
their motor contributions sum to zero. A strict solution requires
a positive sum from the terminals on that pair. Intersect these
necessary conditions over the 49 terminal coefficient pairs in
−3 through +3. For each surviving pair try the four bank coefficients
over the same range and require positive margins on all 16 examples.
Correct answers enter only this **design search**. They never enter
the detached controller.

Stop at the first solution. This occurred at bank 127,040 after
21,815,437 terminal signature pairs. Only two such pairs got past
the necessary conditions. The search tested 12,097 complete sets
of votes. No search with a connection between E and F was needed.
An initial vectorized implementation and a portable reproduction
agreed on the first solution and all counters. These counts describe
the search order. They do not measure scarcity in genotype space
or establish a minimum circuit size.

## Where the outcome distinction appears

Each row reads u and the previous values indicated by primes. Clamp
every update to ±1,023. Multiply the sign by the indicated gather
coefficient. The usual gain is 96. Rest receives opposite weights.

| Row | Update | Gather coefficient |
|---|---|---:|
| A | u + A′ | −3 |
| B | A′ | −2 |
| C | A′ + C′ | +3 |
| D | u − A′ − B′ + C′ − D′ | −3 |
| E | u − C′ + D′ − E′ | +2 |
| F | u + A′ − B′ + D′ | −2 |

One 90-allele strand and one empty strand suffice. Six blank growth
steps and 48 unit point edits describe a path in permitted allele
space. This says nothing about whether a particular developmental
history could traverse it.

By reading nine A=432, B=384 and C=1,023 for all four histories.
The time at which C first reaches its cap differs. D receives its
previous value before convergence. The table shows how D and E
then differ across the two pre-query boundaries.

| First pair | First outcome | C first at cap | D at 9 | E at 9 | D,E at 13 | D,E at 14 |
|---|---:|---:|---:|---:|---|---|
| 24,24 | 84 | 8 | 135 | −711 | −57, −741 | −72, −291 |
| 24,24 | 12 | 9 | 264 | −552 | 72, −1,023 | −201, 120 |
| 72,72 | 84 | 7 | 264 | −1,023 | 72, −1,023 | −201, 120 |
| 72,72 | 12 | 7 | 120 | −345 | −72, −315 | −57, −732 |

At reading nine D=264 in exactly the two histories where 72 is the
high-outcome cue. All four D values are **positive**. A motor reading
D's sign at this time cannot distinguish them. Its magnitude matters
later. After the common prefix has saturated C, D alternates under the
common neutral readings. A difference survives with its sign reversed
at each update. The [swap test](README.md#which-experience-matters)
intervenes at reading nine before querying either cue.

## How the same query changes meaning

Write a,b,d,e for the A,B,D,E values just before a query (x,x).
Here b=a−48. Let k=1,023−a−b, equal to −177 or −273 depending
on gap. After the first query reading D₁=x+k−d and
E₁=clip(x−1,023+d−e). After the second,

    D₂ = d − 48 − x
    E₂ = clip(x − 1,023 + D₁ − E₁)
    F₂ = 3x + k − d

A, B and C stay positive, so their combined vote is −2.
This leaves −2 − 3 sign(D₂) + 2 sign(E₂) − 2 sign(F₂).

* When 24 is the high-outcome cue, D₂ and E₂ are negative.
  F₂ is negative at 24 and nonnegative at 72. Its vote makes
  gather win only at 24.
* When 72 is the high-outcome cue and the gap is six, E₂ and
  F₂ stay negative. Now D₂ is 24−x. It is zero at 24 and
  negative at 72. This gives rest then gather.
* For that same association at gap seven, D₂ is negative,
  E₂=2x−72 and F₂=3x−72. At 24, F₂ is exactly zero and
  E₂ negative. At 72 both are positive. Again rest then gather.

These are crossings in different rows of a fixed controller. The
private state changes which crossing decides a later action.
