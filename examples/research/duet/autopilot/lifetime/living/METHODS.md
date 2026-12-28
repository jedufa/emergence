# Living stock assay and checks

The [plan](PLAN.md) extends the [four-person stock protocol](../ecology/SUPPLY_PLAN.md)
to the two [reversal census lists](../reversal/PLAN.md). The labels
`level` and `order` identify the archived origin lists. Both receive
the same physical assay here. The census picked the minimum independent
draw, breaking ties by UID, among living agents aged 7–128 at tick
57,596. No replacement is allowed. Use the founding seed and UID
together for identity.

## From the census to a live choice

The [native driver](native.py) verifies both registered lists, every
archived census row and both original build receipts. It reruns each
sampled origin to tick 57,600, checking the complete roster, selected
controller, counters, entry frame and private trace hashes. Each stock
starts from a distinct copy of that same state. The original population
never receives the effects of the experiment. Other agents are removed,
mutation is frozen and a lone occupant cannot breed. The intervention
also replaces local food and scent. These are isolated, assisted
assays, unsuitable for estimating unassisted survival.

Abundant means 512 units before site update. Fixed amounts are the
stock at choice. The [stock calculation](../ecology/stock.hpp) uses a
shadow update to choose initial food. The live world performs its own
ordinary site update. At every stock a gather can take the agent's full
4–7 units. Hidden spoilage supplies the sign only after the decision.
All seven actions remain available. Activity, movement, upkeep and fatal
intakes retain their native costs. Terminal events count as decisions.
An agent that dies does not receive another private update.

Each person receives both starting polarities of the original balanced
eight-tick packets. The first two phases have different lengths drawn
from 16, 24, 32, 40 and the last lasts 16 ticks. Every stock uses exactly
the same schedule. There are six separate arms per polarity.

| Arm | Difference from the switched copy |
| --- | --- |
| switch | The cue predicts a good gather under a mapping that reverses twice. |
| steady | Keep the initial mapping throughout. |
| scrambled | Use the second, orthogonal packet sign for the consequence. |
| neutral | Hold the cue feature at zero while keeping switched payoffs. |
| reset | Zero the private hidden vector just before each change. |
| sham | Copy and restore the hidden vector at those instants. |

The [reader](measure.py) reuses the original scalar audits of scores,
actions, ages, private updates, decisions before unequal feedback, costs
and terminal states. Sham must reproduce switch exactly. Each living
entry also runs ten separate fixed-policy checks per stock, covering all
seven actions and energy death. At the first choice divergence against
abundant, replacing just the two stock features in its scores must
recover all seven fixed-stock scores. Every earlier decision and realized
feedback must agree. Subsequent outcomes can reflect different movement,
physiology and local history.

## Tables and denominators

- [origins.csv](data/origins.csv) keeps every assigned origin. Blank
  fields mean unavailable. The first and second switch indices are
  zero-based within the assay. A trace digest covers the complete native
  output for all stocks, polarities, calibration copies and arms, with
  the frame and prior state checked separately against the source census.
- [branches.csv](data/branches.csv) records every sampled copy. Suffixes
  0, 1, 2 refer to the first 16 scheduled decisions in each successive
  phase. Correct means gather on good food or rest on harmful food.
  Other actions and unexposed positions score zero. Positive and negative
  count signed harvests followed by a surviving physical update. This
  says nothing about whether a controller used the feedback. Costs, net
  energy and action totals cover the entire schedule including extra
  ticks. `arm_split` is the first changed choice against switch while both
  are alive. `split_tick` compares with the matching abundant copy.
  Blank split fields mean no different choice before the common path ends.
- [summary.csv](data/summary.csv) separates all arms and breaks out switch
  by original list and fixed starting energy band. Every row pools
  opposite polarities. `complete` means a decision on every scheduled tick,
  even a fatal final decision. `alive_at_end` requires survival too.
  `complete_harvest` requires a gather in each post-change window.
  `complete_feedback` requires a surviving gather in each. `complete_both`
  requires rest and gather in each. `complete_both_feedback` adds a
  surviving gather to that condition. `complete_both_signs` requires
  rest and both signs of surviving harvest in each window. UID counts
  report at least one qualifying polarity and, separately, both.
- [paired.csv](data/paired.csv) compares the switched copy at each fixed
  stock with abundant at identical UID and polarity. Gain and loss denote
  fixed-only and abundant-only occurrences. These copies are dependent.

## Additional scent diagnostic

This diagnostic was added after the stock plan. At each recorded state,
change feature 8 alone in all seven scores to −16 and +16, then choose
the first maximum as in the native kernel. In the neutral arm **both
signs are hypothetical**. In the other arms one is the observed sign
and the other a counterfactual. No alternate score enters the world.

[weights.csv](data/weights.csv) records the expressed gather weight at
index 88 minus the rest weight at index 8. [scent.csv](data/scent.csv)
aggregates the per-copy `scent_` columns. The ordered pair names the
winning actions at low and high cue. A move or attack on either side
is counted under one or both other winners, outside the rest/gather
flips. This differs from `cue_flips`, which counts any changed action
under negation of the observed cue, leaving zero unchanged. The two
post-change flip fields restrict the rest/gather check to each window.
See the [motor constraints](../reference/README.md).

## Additional reset check

[reset.py](reset.py) reads switch and reset decisions directly from the
same private transcripts. Before the first different action it requires
identical physical inputs and outcomes. At the split all 16 features must
still agree. The [compact records](data/reset.csv) retain both hidden
states and score vectors. For each of seven actions the independent
check sums the differences of hidden signs multiplied by the corresponding
two-strand motor weights and gain. This must exactly recover the observed
score difference. The fast check uses those retained records and the
original captured strands. Native replay additionally tests the entire
common path. State reset can change behavior without improving it.

## Reproduction

Run the fast receipt audit and tests from the repository root.

```sh
python3 -BS -m examples.research.duet.autopilot.lifetime.living.run
python3 -BS -m examples.research.duet.autopilot.lifetime.living.reset
python3 -BS -m unittest examples.research.duet.autopilot.lifetime.living.test_living
```

For native replay choose an empty private directory outside the checkout.
The second command independently audits every step before comparing the
public tables. Remove the private scratch directory after verification.

```sh
P=examples.research.duet.autopilot.lifetime.living
python3 -BS -m "$P.native" --work "$PRIVATE_DIR" --jobs 4 --all
python3 -BS -m "$P.run" --work "$PRIVATE_DIR"
python3 -BS -m "$P.reset" --work "$PRIVATE_DIR"
```

The [receipts](data/results.json) bind the census and reader digests,
compact tables, transformed main and alternate source inventories.
Aggregate checks alone cannot replace replay of the hidden and physical
trajectories.
