# How many memory readings determine the next choices?

Among the 824 archived W32 individuals with divergent continuations,
**674 need one coordinate, 137 need two, and 13 need three** within the
family below. The [previous analysis](REDUCTION.md) left 29 widths open.
This pass settles 22 at two and seven at three. Each of the 29 has an
executable equation. The large tables used to prove them can be discarded
after verification.

The archive supplies real controllers and starting states. The subsequent
histories are detached counterfactual probes. They establish what could happen
from those starts under these rules. They give no estimate of how often the
sequences arose in a living world, whether changing a choice helped, whether
it was learned, or why a lineage persisted.

## Exactly what is being minimized

At a complete offer boundary, fix a subset of the raw memory entries $h_i$
and their recurrent input sums $p_i = \sum_j R_{ij} h_j$. A subset suffices
when any two reachable histories agreeing on those values give identical
winning actions under **every** common finite continuation. A deterministic
transformation of the values is allowed. No other history, clock, age, or
start label is available to the decoder.

Use only the four post-gap starts of that individual, its four family cue
pairs, and its fixed action scores and motor gains. An offer has two cue
readings followed by payment. The environment specifies target 0 or 5.
Payment is 84 for matching it, 12 for choosing the other binary action, and
48 for any other action. The first maximum wins a tie. No more gaps are
inserted. This is the [same domain as the previous proof](REDUCTION.md#scope-of-the-answer).

This minimum counts chosen coordinates. It does not measure bits, number of
distinct future behaviours, information outside this family of coordinates,
biological complexity, or intelligence. A single unrestricted integer could
encode the whole finite state.

## Example 1 — A past payment hidden in one sign

Take individual 168477 from origin 1782943142. The rank construction used
four sums. Two raw entries suffice, $c=h_2$ and $e=h_4$. Over all 2,275
reachable raw states the first five entries are exactly

$$
p=48-36\operatorname{sign}(c), \qquad
(h_0,h_1,h_2,h_3,h_4)=(-p,c+p,c,p,e).
$$

Here $p$ denotes a payment, distinct from the recurrent sums $p_i$.
The four starts use a neutral reading of 48. A positive $c$ identifies
payment 12 and a negative $c$ identifies 84. The level cue has two equal
readings. At the end of the offer $c$ equals the cue value minus the
payment. The start value $c=0$ gives the neutral case. The archive's sixth
entry has no effect on future winners in this experiment.

The script recovered these coefficients by checking a constant, an integer
multiple of one coordinate, and a multiple of its sign against every reached
state. It did not receive labels saying what the sign meant. The physical
interpretation follows from the actual recurrence. This does not imply the
organism explicitly represented a payment as a concept.

### Why a change can take fourteen more offers to show up

The [single-scent audit](payment.py) checks a shorter equation for this
individual only. It also recovers the sixth row as $p$. Let $x$ be the
scent repeated in the two cue readings and let $C$ clip to $[-1023,1023]$.
**Choose action 5 exactly when the scent exceeds the previous payment and
row 4 is positive. Otherwise choose 0.** For the new earned payment $P$,
the complete update is

$$
u=c+p-x,\qquad f=C(u-C(u-e)),\qquad
(c',e')=(x-P,C(p-P-f)).
$$

To see why, substitute the reconstructed rows into the two cue updates.
The three rows voting in the reduced table become $p-x$, $p$, and $f$.
The middle one is positive. Since $|u|<1023$, the sign of $f$ is the sign
of $e$. The original sign table then reduces to the two comparisons above.
The audit checks all 18,200 transitions against the six-row controller and
the separately derived minimum rule.

The three distinct start keys have $p=48$. Only one of the three responds
immediately to different scents. The other 2,272 reachable keys follow
payments of 12 or 84, outside the scent range of 24 through 72. At these
keys the current scent cannot change the immediate choice. It can still
change the value left in memory by clipping.

For example, start at $(28,-1023)$, reached by history `01111111132`.
Change scent 24 to 40 and hold target 0 fixed. Both copies choose 0
and earn 84. The inner clip in $f$ turns 1,039 into 1,023 in the first
copy and leaves 1,023 unchanged in the second. Their new states are
$(-60,935)$ and $(-44,951)$. Now use scent 24 and alternate targets
5 and 0, starting with 5. The first thirteen further choices agree.
Their states are then $(12,1)$ and $(12,-15)$. On the fourteenth common
offer the first chooses 5 and the second chooses 0.

The audit compares each post-payment key under both targets and all six
unordered pairs of different scents. It partitions successor states by
the actions available on the next offer, then refines by all eight
successor classes until stable. Each refinement tests one more common
offer. The fixed point has 30 classes on the full graph. Of **27,264
contrasts**, 26,876 cannot diverge on any common future. For the other
388, the shortest separating future requires 14 offers in 20 contrasts,
15 in 40 and 16 in 328. These counts give equal weight to keys and edits.
They measure neither their natural frequency nor the value of the delay.

## Example 2 — Ten units of memory reverse the winner

For individual 170474 from origin 1793392748, histories `003521` and
`042533` reach $(-175,209,-486,-319)$ and $(-175,209,-486,-329)$.
The first three entries agree. Present the same pair $(24,24)$.
The first three entries still agree at $(-175,-117,-661)$. The fourth
entry ends at $+7$ in one history and $-3$ in the other.

The two leading action scores go from 838 against 793 to 1030 against
1177. The sign change costs action 0 a relative 192 points and reverses
the winner from 0 to 5. This pair rules out every selection made entirely
from the coordinates on which it agrees. Six pairs together exclude all
28 choices of two coordinates among the four entries and four sums.

Three raw values suffice. Write $a=h_0$, $b=h_1$ and $d=h_3$. With $C$
denoting clipping to $[-1023,1023]$, every reading $x$ updates them by

$$
(a',b',d') = (C(-x-a), C(-a-b), C(-x+a-d)).
$$

The omitted entry $h_2$ updates by $C(h_2-b)$. Its vote uses only its sign
after both cue readings. An interval proof over 138,549 keys $(a,b)$
allows its value **after the first cue reading** to be replaced by $-1023$
for that computation. Its offered sign is therefore

$$
\operatorname{sign}(C(-1023-C(-a-b))) =
\begin{cases}
-1 & a+b < 1023,\\
0 & a+b \ge 1023.
\end{cases}
$$

This shortcut reproduces the relevant sign. The hidden value itself may
differ. The simulator is never altered.

## Reproduce the result

Use Python 3.10+ and a C++20 g++ compiler. Run from the repository root.
An already verified catalog can be reused. All working tables and compiler
outputs live in an external temporary directory.

```sh
work=$(mktemp -d)
retrospect() { python3 -BS -m examples.research.duet.eimf retrospect "$@"; }
retrospect w32 --catalog > "$work/catalog.json"
retrospect minimum "$work/catalog.json" > "$work/minimum.json"
retrospect --verify "$work/minimum.json" minimum "$work/catalog.json"
retrospect payment "$work/catalog.json" > "$work/payment.json"
retrospect --verify "$work/payment.json" payment "$work/catalog.json"
python3 -BS -m unittest examples.research.duet.eimf.retrospect.w32.test_minimum
python3 -BS -m unittest examples.research.duet.eimf.retrospect.w32.test_payment
```

The optional Python call
`minimum.verify(catalog_path, minimum_path, audit_decoder=True)`
also runs the Python decoder on all 11,618,040 edges of the twenty exact
quotients. This slower audit compares the compact equations with the C++
tables independently of the C++ shortcut check.

The catalog must match the pinned reconstruction. The minimum reader
rebuilds the verified roster panel, checks the rank constructions, and
replays the previous 803 negative witnesses on the 215 residual controllers.
It relies on the catalog's earlier scalar and conditional proofs for their
already settled upper bounds. The original gaps with different choices
exclude zero coordinates. Only cases whose prior bounds disagree enter
the new proof search.

To reproduce the second example, pass the saved catalog path to
`minimum.evaluator`. It regenerates one of the previously open cases.
The two histories each start with an index 0 through 3. Subsequent digits
encode twice the cue index plus one if the environment's target is 5.

```python
from examples.research.duet.eimf.retrospect.w32 import minimum

rule = minimum.evaluator(catalog_path, 1793392748, 170474)
for word in ("003521", "042533"):
    state = rule.project(rule.case[3][int(word[0])])
    for digit in map(int, word[1:]):
        _, state = rule.offer(state, digit // 2, 5 * (digit % 2))
    print(state, rule.offer(state, 0, 0)[0])
```

The predicted states and winners are $(-175,209,-319)$ with 0 and
$(-175,209,-329)$ with 5. Continue only from the rule's own starts and
successors. The four start vectors in the result are already projected.

## How the proofs work

1. **Lower bounds.** The [CPU search](minimum.cpp) compares reachable
   histories that agree on selected coordinates. Sometimes it expands only
   states that widen a candidate row's observed range. That pruning supplies
   hypotheses only. [Python](minimum.py) replays all 111 additional pairs
   through the raw equations and the catalog formula, checking both winners
   and transitions. It counts a pair against a subset only if every selected
   value agrees and a common suffix gives different actions. Missing pairs
   and different projected successors alone establish no lower bound.
2. **Twenty exhaustive quotients.** Start from the four raw vectors and
   explore all eight symbols until no new raw state remains. Require equal
   projected keys to agree on all four winners and all eight projected
   successors. Induction then covers every continuation. The twenty completed
   traversals contain 4,338,024 raw states and 1,452,255 projected keys,
   counted separately per controller. Python checks closure of the decoded
   quotient and reachability of every key from the projected starts.
3. **Three interval proofs.** Omit a row with no outgoing connection to
   the retained rows after signed substitutions. Keep an interval for it per
   retained key or per smaller set of parents closed under incoming links.
   A clipped affine update is monotone in that one uncertain row for fixed
   parents. Endpoints enclose every successor, including when a coefficient
   is negative. Merge ranges and revisit widened keys. With full context,
   require a unique winner over every possible offered sign including zero.
   With fewer parents, require a unique omitted sign and propagate all prices
   allowed by the cue's decision table. Python independently checks all
   starts, every interval, each possible payment, and every successor over
   354,715 total interval keys.
4. **Six rank proofs.** The previous exact recurrence already uses three
   sums. The newly replayed pairs exclude all two-coordinate alternatives.
   One controller, 167266, needed the extra extrema search. Its saved
   witnesses include histories longer than a hundred offers. These are
   constructive examples, with no shortest-path claim.

The default raw search cap is 750,000 states per controller. The interval
search permits that many keys and four times as many queue visits. Partial
graphs and extrema searches can never certify an upper bound. Any mismatch
between final bounds stops the command. Neither the counts nor the table
digests are used as substitutes for these checks.

## Read the compact formulas

Each new case links back to a catalog formula by `rank_id`. Indices 0 through
$n-1$ in `coordinates` denote raw rows. Indices $n$ through $2n-1$ denote
their recurrent sums. The rank convention subtracts folded constants,
as in [the earlier construction](REDUCTION.md#reading-a-record).

- For twenty cases `first` gives one term $[b,s,w_1,\ldots,w_k]$ per
  retained catalog row. Start the offer with the surrogate vector
  $u=C(b+sx+w\cdot z)$ evaluated entry by entry on the first cue reading
  $x$ and selected values $z$. Convert it to the rank state $Bu$. Continue
  with the original second cue, winner table, and earned payment. Recover
  the chosen raw rows or sums from the updated vector.
- For three cases `lift` constructs a surrogate vector **before** the offer.
  A list encodes $C(b+w\cdot z)$. An object encodes
  $b+wz_j+v\operatorname{sign}(z_j)$ using `bias`, `weight`, `axis`, and
  `sign`. Convert to the rank state and apply both cue readings.
- The six `rank` cases use the pinned equation unchanged.

For quotient proofs the [shortcut checker](shortcut.inc) accepts a proposed
clipped affine rule only when all actions and projected updates match at
every reachable key. Small signed reconstructions are checked against the
whole raw graph in Python. Interval shortcuts are checked over all
certified ranges. A surrogate row may preserve the outputs while differing
from the physical row. The minimum is a statement about predicting choices.
A compact formula alone cannot establish how evolution discovered it.
