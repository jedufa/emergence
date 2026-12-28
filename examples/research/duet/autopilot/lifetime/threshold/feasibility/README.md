# A robust threshold after opposite meals

28 December 2026 · [Roadmap](../../../../../../../ROADMAP.md#start-here) ·
[D2](../../../../../../../ROADMAP.md#d2-learning-within-one-lifetime) ·
[Earlier threshold probes](../README.md)

## Interpretation

One of 126 archived circuits, UID 169945, could move the middle
decision between rest and gather with both anchors intact when only
scent varied. Four could do so when only stock varied. These are
**post hoc feasibility results** on selected offers in a different
body. They establish dependence on private state after earned meals.
The scent result is explained by an alternating sum of energy balances.
Its response can agree with the latest feedback or go against it even
after identical recent meals. No learning or payoff advantage follows.

## One reproducible example

Transplant the policy, private strands, initial state and energy 16
from UID 169945 (origin 1782119077) to the [isolated calibration
body](../TRANSPLANT.md), UID 1 at site zero. Give both copies the
**same stock 75 and sensed scent 40** on each training step. Let one
copy experience the listed food qualities and the other their exact
opposites. A 1 is beneficial, a 0 harmful. Each gather actually wins,
takes 7 units, and incurs one action cost. There are no upkeep charges
during these steps. Keep the native hazards.

After the final meal, fork fresh copies at stock 38 and present the
sensed scents **62, 0, −15** in separate probes from the same state.
These are in descending order. Both histories rest at 62 and gather at
−15. At scent 0 the result depends on meal order. All 16 current inputs
match within each comparison. The table gives both private values at
the query and the winning middle actions.

| Meals on A | Complement on B | Energy on both | Private A / B | Middle A / B |
|---|---|---:|---:|---|
| 101010 | 010101 | 10 | 6 / −36 | Rest / gather |
| 01101010 | 10010101 | 8 | 0 / −28 | Rest / gather |
| 01010110 | 10101001 | 8 | −28 / 0 | Gather / rest |

At six meals the middle rest score is 261 on both copies. Gather
scores 238 then 430. At eight meals rest scores 286 and gather scores
258 or 354. All five other actions compete. Copying private state
unchanged preserves each decision. Reciprocal exchange transfers it.
Silencing private output removes every middle difference. Quality on
the probe itself is always good and enters after the action. Which
decision wins has no bearing on the correct action in another ecology.

The [common-design search](COMMON.md) was chosen **after** the earlier
examples. It found 400 suitable training offers and 366,002 suitable
ordered query triples across these three comparisons. None used a
common stock for training and query. The stock change could identify
the test phase. The choice of 62, 0, −15 minimizes the prespecified
distance from the earlier levels within this selected search.

For this final design, both native builds repeated each order on the
nine constant training offers within ±1 stock and ±1 sensed scent.
For every resulting history they probed all nine neighbors of each
query center including the center itself, with interventions at the
centers. The minimum winning gap was 4 during training and 5 in intact
query probes. The history effect survives this local perturbation.
The protocol sets the post-update stock using [the existing supply
helper](../../ecology/stock.hpp) and pre-update scent to 65 + 4 times
the desired sensed value. Natural availability of these combinations
has not been established.

### Why the sign can reverse

The donor has just two private rows. The first is zero throughout.
The second starts at h₀ = −18. If Eₜ is the new energy after meal t,
its simultaneous update is

    hₜ = clip(−Eₜ − hₜ₋₁, −1023, 1023).

No clipping occurs here. At even steps this becomes

    h₂ₖ = −18 + Σᵢ(E₂ᵢ₋₁ − E₂ᵢ) = −18 + 8k − 14g,

where i runs from 1 to k and g counts good meals on **even** steps.
Each good meal changes energy by +6 and each harmful one by −8 on
this tape. The private score vector is 96 × sign(h) times
(0, −2, 0, 0, 1, −1, 0). Thus negative h adds 96 to gather, zero
leaves it unchanged and positive h subtracts 96. Two other actions
also receive private offsets.

In the two eight-meal examples side A ends with good then bad and
balances 10, 16, 8 in both cases. Side B ends with bad then good
and balances 10, 2, 8. The earlier order changes g from one to three
on A and from three to one on B. The last two outcomes and last
three balances alone cannot explain the difference. A fixed parity
rule explains both signs with the same coefficients. [The direct
check](common.py) verifies the strands, every selected native private
update and the score offsets against this expression.

## Scope of the search

The [scan plan](PLAN.md) followed the earlier two-donor work. It
retained all 512 assignments, with 384 prior losses and two at entry.
For each of 126 surviving donor circuits, test all 49 unordered pairs
of complementary balanced sequences of lengths 2, 4, 6 and 8. Label
the side ending in bad A. An aligned middle response means A rests and
B gathers. An inverse response means A gathers and B rests. These
labels describe agreement with the **last meal** only.

At each step identify a common strict gather winner on both sides.
Full uptake at every permitted stock means any such offer produces
the same update. The paired sequence may vary by step. A separate
[post hoc restriction](REPEATED.md) requires one offer repeated on
every training step. Explore every post-update stock from 7 to the
actual capacity and sensed scents −16 through 127. Enforce both
stock-dependent features, the width-dependent bill, both survival
ledgers, clock, age and the full physical tape. The measured query
capacities were 142, 126, 129 and 109 respectively.

Strict requires a unique winner. Robust additionally requires a gap of
at least four over all six alternatives everywhere within ±1 stock
and ±1 scent, with the whole neighborhood in range. An ordered triple
allows either orientation, with both extremes correct in both copies.
The table reports origin counts for robust queries. Rows overlap.
Each length starts with the same 126 subjects.

| Meals | Orders reaching the query / assigned pairs | Origins reaching query | Scent triple | Stock triple | Stock aligned | Stock inverse |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 121 / 126 | 121 | 0 | 2 | 0 | 2 |
| 4 | 356 / 378 | 120 | 0 | 3 | 1 | 2 |
| 6 | 1,174 / 1,260 | 120 | 1 | 4 | 2 | 3 |
| 8 | 4,046 / 4,410 | 118 | 1 | 3 | 1 | 3 |
| Any | 5,697 / 6,174 | 121 | 1 | 4 | 2 | 4 |

The scorer excluded 244 pairs at the first missing common gather and
233 at the first death. Eight origins showed any private score
difference. Requiring just one changing offer, allowing three
unconstrained offers, or relaxing the query to strict winners yielded
no additional origins beyond the four with a robust stock triple.
UIDs 169945 and 167386 attained both directions across histories.
UIDs 169809 and 170009 attained only inverse stock thresholds. The
first aligned stock triple appeared after four meals for UID 167386.
All four remained eligible for stock under the repeated-offer check.
Of 133 paired routes with any robust single-offer difference, 116
could repeat a single strict training offer. These numbers include
overlapping histories of the same four donors.

## Audit and reproduction

[Results](results.json) separate the original scan, repeated-offer
restriction and common design. [Denominators](origins.csv) retain
every exposed origin and length. [Cases](cases.jsonl) record first
examples by direction, target and length. [Receipts](receipts.jsonl)
contain the balances, central scores, minimum gaps and transcript
digests. The [calibration](calibration.json) preserves the shared
physical tape at every possible width and two build stamps.

The full grid was evaluated by exact affine inequalities under each
stock. The final donor also had a direct pointwise seven-score check.
Only the specified witnesses were replayed in the native fixture.
Each build agreed with independent scalar reconstruction on 1,852
initial, 1,772 repeated-offer and 2,340 common-design decisions, in
addition to the 63 calibration decisions. These are CPU individual
reference checks with no new evolutionary histories.

Run from the repository root. The default check regenerates the
search and every selected transcript from the archived data and
calibration tape. The last command builds and runs both disposable
native references in a writable temporary directory.

```sh
Q=examples.research.duet.autopilot.lifetime.threshold.feasibility
python3 -BS -m unittest -v "$Q.test_feasibility"
python3 -BS -m "$Q.run"
python3 -BS -m "$Q.run" --replay
```
