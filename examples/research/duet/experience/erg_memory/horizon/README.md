# Five common balances can leave a different choice. Six erase it.

28 December 2026 · [Initial plan](PLAN.md) · [Follow-up](FOLLOWUP.md) · [GPU study](../RESULTS.md)

The six-row vector4 controller can carry a difference in the sixth most
recent energy balance all the way to a winning action. After **six
identical recent balances** that direct route is closed. A second result
limits what we can infer from the population experiments. A fixed rule
with only three rows can exploit regularity in the food supply, and the
same substitution used in the GPU study can silence that rule.

These are host-side tests of supplied controllers and input histories.
No world was simulated, no founders were added and no device was used.
Whether evolved organisms used either mechanism remains open.

## Why the window closes

Hold the inherited controller and native weights fixed. At the final
choice, keep identity, age, physical state and current observations equal.
Use the same scoring rule in the two copies. Each past input is a balance
after all payments and effects, including any reproductive costs.

In [Net::apply](../../cuda/genes.hpp) the first row depends only on the
current balance. Each later row uses that balance plus earlier rows from
the previous step. After one common input the first row agrees. After
two, both first rows agree. The same induction works through width *w*.
Clipping equal values gives equal results. The [packed update](../../cuda/final/cache.cuh)
implements the same dependency order. The score adjustments and native
winner must then agree. An empty circuit contributes zero.

Label balances A through F, newest first. [Challenge substitution](../../cuda/final/hot.cuh)
replays with B in place of C for that choice only, when at least three
balances and three rows exist. This still uses at most *w* readings.
At width three, **two** common inputs now suffice for identical scoring
even when the stored states differ. Older inputs remain available at
greater widths. A birth starts from zero hidden state.

This bound applies to the direct contribution of private history. An
earlier event may still affect a later balance, location, resource, social
interaction or inherited trait. The bound also leaves other controller
models, including recurrent ones, untested.

## An example at the limit

The first five rows delay a reading. The last computes A−F. Its positive
sign favors gathering and its negative sign favors resting. A fixed
physical score gives rest 32 and every other action zero before the
memory adjustment. Every winner below is unique among seven actions.

| Supplied balances in time order | Final row | Rest score | Gather score | Winner |
| --- | ---: | ---: | ---: | --- |
| 34, 27, then five 32s | +5 | −64 | 96 | Gather |
| 34, 39, then five 32s | −7 | 128 | −96 | Rest |
| Either history with a sixth 32 | 0 | 32 | 0 | Rest |

Removing the last delay connection made both gather. Restoring it restored
the split. Substitution left these choices unchanged because B and C
already agreed. In a separate three-row A−C example the same 27 and 39
followed by **two** 32s gave gather and rest. Substitution yielded two
rests. Returning to intact scoring restored the split.

## Differential check

Use 512 synthetic pairs per width and suffix length, 21,504 pairs in all.
Both members of a pair received identical genes, physical weights and
current observation. Values included 1, 32, 1,023 and 32,767 to exercise
clipping. The random histories need not be physically attainable.

**All 13,824 pairs at or beyond their width agreed** on scoring state,
motor adjustments and winners in both scoring modes. The table shows
pairs with different winners just inside the bound. Each count is out of
512. Both modes use the same pairs.

| Width | Common balances | Intact | C replaced by B |
| --- | ---: | ---: | ---: |
| 2 | 1 | 37 | 37 |
| 3 | 2 | 37 | 0 |
| 4 | 3 | 10 | 12 |
| 5 | 4 | 11 | 21 |
| 6 | 5 | 5 | 8 |
| 6 | 6 | 0 | 0 |

At width six with five common balances, 61 intact pairs differed in
hidden values, eight in motor adjustments and five in winning action.
Under substitution those counts were 72, 12 and eight. The observed
increase motivated the following constructed example. These frequencies
describe only the supplied stress tests.

## How substitution can reveal an older difference

Give twice as much motor weight to the sign of C−B as to the sign of
F−E. For two inputs, F is 27 or 39. In both, E,D,C,B,A are 32,32,32,25,30.
The +7 from C−B makes both gather. Replacing C with B sets the dominant
term to zero. Now F−E contributes −5 or +7 before taking its sign.
The choices split into rest and gather. Silencing this older output
makes both substituted copies rest. Thus the same intervention can
remove the influence of one comparison while exposing another.

## A fixed reflex can exploit the two-tick food schedule

On one historical field we checked all 1,024 sites at ticks 57,616–57,631.
At each probe, supply a past gather from energy 34, followed by one idle
tick. Let a three-row controller gather when B−C is positive. Successful
intake gives +5 net and spoiled intake −7. Replacing C with B makes
this rule rest in both cases. There is no update to the policy.

| Source of supplied food sign | Agreed with current sign | Gathers | Good gathers | Total hypothetical payoff |
| --- | ---: | ---: | ---: | ---: |
| Two ticks earlier | 15,427 / 16,384 | 10,259 | 9,796 | +45,739 |
| One tick earlier, relabeled control | 8,359 / 16,384 | 10,285 | 6,275 | +3,305 |
| Always gather | — | 16,384 | 10,290 | +8,792 |
| Always rest or use substitution | — | 0 | 0 | 0 |

The [food rule](../../cuda/overlay.hpp) alternates two schedules per
site. Each holds its draw for eight visits to its phase of the clock.
In this 16-tick window, 14 comparisons per site used the very same
draw at the two-tick offset. Of the 15,427 matches, **14,336 were
guaranteed**. At a block boundary only 1,091 of 2,048 matched.

Each probe supplies feedback from a previous harvest even when repeated
use of the policy would have prevented that harvest. The exercise omits
health, movement, upkeep, stock limits and reproduction. The totals
are neither returns from a living trajectory nor evidence of learning.
A future live comparison should alter the persistence of food quality at
fixed marginal risk and record when a surviving individual actually
gathered, changed location and obtained feedback.

## Verification

Run the following from this directory on Linux x86-64. The first command
uses Python only. The second additionally needs g++ with C++20 and the
undefined-behavior sanitizer. Both compare against [records.txt](records.txt)
and [receipt.json](receipt.json).

```sh
python3 -BS verify_horizon.py
python3 -BS verify_horizon.py --native
python3 -BS -m unittest test_horizon
```

[probe.cpp](probe.cpp) compares native serial scoring and the packed
vector4 functions through the repository's host adapter. It checks startup
at ages zero through six across all launch splits, including stale data
from a previous slot occupant. All 196 startup comparisons passed.
Two g++ 14.2.0 builds matched byte for byte. [oracle.py](oracle.py)
reconstructs the paired counts from the prescribed seed, uses closed
forms for the examples and checks the food draws with the repository's
[Python reference](../../crosscheck/test_diploid_oracle.py). It computes
the expected startup count. The startup behavior itself is exercised in
the native builds.

Record fields after the first token follow this order. A scoring flag
of 1 means substitution. Actions 0 and 5 mean rest and gather.

* `witness` — condition, prior balance, scoring flag, final row, winner,
  rest and gather totals.
* `startup` — number of matched startup checks.
* `pairs` — width, common balances, scoring flag, pairs, differences in
  scoring state, adjustment vector and winner.
* `response` — condition, supplied balance or net change, scoring flag,
  third row, sixth row (zero if absent), winner, rest and gather totals.
* `food` — lag, positions, agreement, good positions, gathers, good
  gathers, intact, substituted and always-gather payoff.
