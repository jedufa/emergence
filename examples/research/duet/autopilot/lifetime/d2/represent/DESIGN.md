# How the witnesses were built

[Results](README.md) · [Executable coefficients](circuit.py) · [Prior plan](PLAN.md)

These are positive controls designed with the answers available to
the researcher. The controller receives only scalar readings. No
fitness ranking, environment, clock or task label enters the native
reader. Every score used in construction is a design score.

## One exposure, one question

This simpler example was derived by hand from a three-bit parity
identity. Give a neutral 48, a cue of 24 or 72, a consequence of 12
or 84, and a query of 24 or 72. Gather on a match after the high
consequence and on a mismatch after the low one. This interpretation
assumes that the other cue has the opposite value.

Let c, h and x denote the cue, consequence and query **minus 48**.
Three delay rows hold the three previous raw readings. Three more
rows produce x+h−c, x−h+c and −x+h+c on the last update. For example,
the first of those rows actually receives the raw query plus the
raw consequence minus the raw cue and the neutral 48. The magnitudes
24, 36 and 24 satisfy strict triangle inequalities. With all three
signs positive every row votes positive. With exactly one negative
sign two rows vote negative. Negating all inputs covers the remaining
cases. The majority therefore has sign equal to the product of the
three signs. All eight answers were uniquely correct. A reset left
four. No self-link is needed at this short delay. This formula gives
a margin of at least 12 in each row before the sign operation.

## From search to a four-row prototype

For the longer test the initial search tried a bank of three ordered
rows followed by three independent readouts. Each row combined the
input and earlier bank values with ternary coefficients. It needed
at least one such source. Choose the orientation with the first
nonzero coefficient positive, then try all three self-links. There
are 3 × 12 × 39 = 1,404 ordered banks and 120 readout choices per
bank. At the final questions reduce readouts giving the same or
opposite signs to one representative with fewest nonzero coefficients,
breaking ties by enumeration order. Ignore silent patterns. Try triples
of distinct oriented representatives with unit signed motor votes.
Each triple must win strictly on every example. Prefer fewer nonzero
input and link coefficients. No global minimality claim follows.

[The reproducible search](search.cpp) found no passing triple at
both gaps together in either family. For repeated levels at gap six
it counted three passing triples, at seven none. For ordered cues
at six it counted none, at seven 280. Those counts include redundant
banks and do not estimate the number of controllers or the chance of
evolving one. The least-cost examples had 19 and 13 nonzero input
and link coefficients before simplification, respectively. The level
example remains in the results. In the order example one bank row
was unused and one readout repeated an existing bank row exactly.
Removing both leaves the four rows A through D below with votes
(−1,0,1,1). The design still missed six questions at gap six.
It introduced no new data or population.

To repeat the search, run from the repository root. Family 0 denotes
levels and family 1 order. Each printed readout gives the input,
three bank links and its own diagonal, followed by its motor vote.

```sh
d=examples/research/duet/autopilot/lifetime/d2/represent
tmp=$(mktemp -d)
g++ -std=c++20 -O3 "$d/search.cpp" -o "$tmp/search"
"$tmp/search"
```

## The six-row solution

Inspection of the two gap parities suggested adding delayed copies
of C and D. The decision uses the difference of the current pair
and its one-step delay. B supplies a positive offset. Doubling the
other coefficients allows the offset to count as half a vote without
fractional alleles. I chose these additions analytically after seeing
the prototype's hidden values. Follow-up timing and amplitude checks
used the resulting fixed controller.

Write primes for the previous values and u for the current reading.
Apply the ordinary ±1,023 clamp to every update.

| Row | Update | Gather coefficient |
|---|---|---:|
| A | u − A′ | −2 |
| B | A′ + B′ | 1 |
| C | u + B′ − C′ | 2 |
| D | u − B′ − D′ | 2 |
| E | C′ | −2 |
| F | D′ | −2 |

Only the sign of each updated row reaches its motor coefficient.
Let s be +1 if the first cue was (24,72), h be +1 if the first outcome
was high, and q be +1 if asked about (24,72). Each is −1 otherwise.
Correct gather requires shq positive.

For the prescribed gaps no row clips. Define Z by C=A+Z and D=A−Z.
Then Z at update t is B at t−1 minus Z at t−1. Substituting B's
update gives Z at t−2 plus A at t−2. The even A values at steps 2, 4
and 6 are 48s, 48s−36h and −36h. Their sum is z = 96s−72h. After
the seventh reading A is 48. It alternates 0 and 48 until the query.
Thus Z at even updates 8 onward, up to and including the last
even update, stays z. Its magnitude is 24 when s=h and 168 otherwise.
The complementary odd values through the question are large enough
to give opposite signs in the corresponding pair.

* At gap seven the final update is 16. A is 48q and C,D are
  48q±z. The delayed pair has opposite signs. The signed sum of
  votes is **1 + 2shq**.
* At gap six the final update is 15. A is 48+48q. The current pair
  has opposite signs. The delayed pair equals −24q±z. When s=h,
  exactly one delayed row is zero and the other has sign −q.
  Otherwise their signs cancel. The vote is **shq**.

B is positive in both cases. This explains the fragility at gap six.
Moving both outcomes one unit closer to 48 increases the smaller
magnitude of z to 26. Then even the matching pair of delayed signs
cancels.

## Physical representation

The [growth genome](../../../../experience/growth/genome.hpp) stores
row i starting at offset i(i+9), zero based. Input is at offset zero,
rest and gather at 2 and 7. Earlier-row links and the diagonal are
at 9+2j for j from zero to i. The [diagonal build](../../../../experience/duplication/recurrence/driver.py)
reads the sign of the summed diagonal alleles. This includes the +1
self-link on B. Ordinary feedforward growth alone ignores that address.

Use one six-row strand of 90 signed alleles and one empty strand,
permitted by the [zero floor](../../../../experience/duplication/recurrence/experiment.cpp).
Starting with blank genes, six one-row extensions while all source
rows are silent leave zero alleles even under copying. Once all sites
exist, walk each nonzero allele from zero in unit steps. The first
22 mutation addresses are permuted by the legacy mapping and later
addresses are direct. Both signs of each edit exist. No absolute
value exceeds two against the allowed three. The ordered example
uses 12 input and link edits and 22 motor edits, counting both rest
and gather. The short and level designs require 21 and 25 edits.
These are paths through permitted allele space. They do not prove
that a particular random stream, viable ancestry or selected lineage
can realize those paths.
