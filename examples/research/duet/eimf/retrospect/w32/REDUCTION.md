# When does a single memory value explain the choices?

The [final pass](MINIMUM.md) settles the 29 widths left open below.
This document records the earlier bound and how to reproduce it.

The earlier W32 scalar search certified 609 of 824 controllers with divergent
continuations. The second pass investigated the other 215 controllers from 52
populated origins. It found **65 more one-coordinate descriptions**. For the other
150 we can reproduce pairs of histories that rule out every single coordinate
in a specific family of explanations. The question is settled for that family
on this archive. There is room for simpler formulas outside it.

## Scope of the answer

Use the four post-gap states of one archived individual, in gap order, informative
then opposite. An offer consists of one of its four ordered family cue pairs,
then one earned feedback reading. The environment supplies a target of 0 or 5.
The winner earns 84 when correct, 12 for the other binary choice, and 48 for
any other action. The scope includes every finite continuation of such offers,
with the same seven fixed base scores. It excludes new starting vectors, inserted
gaps, changed motor gains, and the living simulator. The preserved output is the
winning action, including the first-maximum tie rule. Other scores can differ.

A coordinate can be a raw row value $h_i$ or its recurrent input
$p_i = \sum_j R_{ij} h_j$ just before the offer. A deterministic function of
one of those values, including the next value of an input-free row, cannot
separate two histories where the chosen value agrees. The bounds below count
selected coordinates. They say nothing about the number of bits, arbitrary
encodings, other linear combinations, or the smallest possible state machine.

## What the archive establishes

- The rank construction alone produces 7 descriptions with one integer,
  153 with two, 50 with three, and 5 with four.
- Conditioning intervals on a single predictor certifies 53 further scalar
  descriptions. Full enumeration certifies another 5. Their raw graphs contain
  335,141 states in total, counted separately per controller.
- The resulting sufficient widths are 65 with one, 115 with two, 31 with three
  and 4 with four. This brings scalar coverage to 674 of the original 824.
- The 803 replayable pairs establish minimum widths of at least one for 65,
  at least two for 144 and at least three for 6, grouped by the strongest
  bound established. The lower and upper bounds agree in 186 cases. For the
  remaining 29, 25 lie between two and three and 4 between two and four.
- The residual cohort has 158 distinct serialized formulas. Matching descriptors
  can come from shared ancestry. Different descriptors can compute identical
  behavior. This is a selected, exploratory set. These counts cannot estimate
  the population frequency of learning or of independent evolutionary discoveries.

### One integer can hide a large graph

Individual 172740 from origin 1783332700 has 118,489 reachable raw states.
The retained value $z=-h_0$ takes 340 values. Define $C$ to clip to the
integer range $[-1023,1023]$. Every cue or payment reading $x$ gives

$$z' = -C(z+x).$$

On this reachable domain the choice is 0 for a pre-offer $z<3$ and 5 otherwise.
This rule works for every cue in this family. The cut at 3 is the first
reachable integer in the second group. Behavior between reachable values is
unspecified. The 340 values are sufficient and may admit further merging.

A different reduction occurs for individual 168520 from origin 1782943142.
Here $z=h_2-h_3$ and $z'=-x-C(z+x)$. For the repeated cue $(x,x)$ the
second updated value of row 3 equals $-C(z+x)$. The sign readout selects
5 exactly when $z+x>0$, with 0 winning at equality. A difference of two rows
can therefore carry a one-integer explanation even when tracking either row
directly is inconvenient.

### Why one coordinate can fail

For individual 170544 from origin 1781115216 the first pair below has
identical first-row values and different second-row values. Both histories
are attainable. Giving both the cue $(24,24)$ produces different winners.

- $(-44,399,0)$ and $(-44,-1023,0)$ agree on $h_0$ and $p_0$. They give 0 and 4.
- $(-40,-291,0)$ and $(32,-291,0)$ agree on $h_1$. They give 4 and 5.
- $(-40,-707,0)$ and $(32,-779,0)$ agree on $p_1=747$. They give 4 and 5.

The third row and its recurrent input are both zero. Together these pairs
exclude every single candidate. Two values suffice, $-h_0$ and $-h_0-h_1$.
These continuations are detached counterfactual probes. They do not assert
that each sequence unfolded in the original living population.

## How to audit the reduction

The historical scanner calls `reduction.analyze(cases, executable, refine=True)`
with the compiled `witness.cpp`. Each case contains the observer's triangular
links, gain-adjusted motors, base, four post-gap starts and four family cue
pairs. The pure Python `reduce_controller(*case)` produces the rank construction.
`offer(formula, state, cue_index, target)` returns the winner and next state.
Only use its own starts and their reachable successors. All indices begin at zero.

1. Fold a row into a constant or signed copy only when every start and the
   synchronous update justify it. Enclose remaining rows in intervals closed
   under every reading in $[12,84]$. The lower-triangular wiring lets the
   calculation finish each parent before bounding a child.
2. Apply each cue to that enclosure and enumerate the resulting box of signs.
   Retain every coordinate that can change the first maximum. Check every
   compressed sign key for conflicting answers. Close this set under recurrent
   parents. The box can include impossible states, which can retain extra rows.
3. For the remaining recurrent matrix, choose independent original rows $B$
   and solve $R=DB$ exactly with rational elimination. Check every entry of the
   product. With $z=Bh$ the reading update becomes

   $$u=C(b+sx+Dz),\qquad z'=Bu.$$

   Here $b$ contains folded constants and $s$ contains sensory weights.
   Consequently equal $z$ implies equal next retained rows and equal future
   winners. The sums in $z$ can exceed the raw clipping interval.
4. For a predictor whose own successor needs only that predictor and the input,
   group reachable states by its value. For each value, propagate an interval
   for every retained row through both cue readings. Require a unique winner
   for every sign tuple in the box. Merge all earned successors and revisit
   widened boxes until closed. Ambiguity or more than 8,192 visits leaves the
   rank proof intact.
5. Seek collisions for smaller subsets. The helper enumerates up to three
   offers from the starts, then adds 128 deterministic walks of length 128.
   It tests immediate answers and up to 1,024 paired continuations of at most
   128 offers per candidate. Python replays every saved pair, checks raw and
   reduced winners and successors, and computes which subsets are excluded.
   Failure to find a pair supplies no lower bound for that subset.
6. Where a single coordinate remains possible, enumerate the entire raw graph
   up to 250,000 states per candidate. Accept only if every state with the same
   predictor agrees on all four answers and all eight successors. Python checks
   every quotient edge against the candidate formula and checks closure and
   start coverage. Exceeding the cap leaves the previous proof intact.

## Reading a record

`rows` identifies the retained raw rows. `coordinates` identifies the basis
rows of the recurrent matrix before the folded constant. `bounds` encloses
the state used by the formula. Each `terms` entry contains a bias, a sensory
weight, a positive denominator and the numerator vector for one row of $D$.
Integer division must have zero remainder. `basis` contains $B$.

For method `rank`, take the signs at positions `read` in the second updated
vector $u$. Map negative, zero and positive to digits 0, 1 and 2. Read the
digits as a base-three index, first position most significant. Index the cue's
`decision` string. A dot lies outside the proved sign box. For methods
`conditional` and `enumerated`, use the greatest `cuts` value at or below
the incoming scalar and select the cue digit in the corresponding answer
string. The cuts compress reachable points only. `linear` preserves the
unrefined construction for inspection.

A witness contains a left history, a right history and one common suffix.
Each history begins with the start index 0 through 3. Every remaining digit,
including every suffix digit, is twice the cue index plus one if the target
is 5. The final suffix digit is the first differing winner. For example,
the first pair in the two-value example uses histories `010` and `100`
with suffix `0`. The helper publishes only constructive pairs. No training
or selection receives this information.
