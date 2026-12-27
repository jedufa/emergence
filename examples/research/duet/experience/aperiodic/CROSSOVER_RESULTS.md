# The order of gains and losses changed which populations gathered

With the visible tick clock masked and no extra memory genes at founding,
populations evolved different preferences under different site histories.
The [planned choice reversal](CROSSOVER.md) passed all three component
tests. The corresponding survival advantage remains uncertain.

## The comparison

Imagine two successive harvests at the same site, each of magnitude six
and each costing one. One sequence is a gain followed by a loss. The
other is a loss followed by a gain. Both start at 77 and end at 75.
The middle balance is 82 in the first case and 70 in the second.
We tested these two orders at the agent's own ending balance, leaving
its remaining inputs and native context fixed.

If the harvests reveal the same site's two latest spoilage outcomes under
the hard regime, these are the theoretical risks of spoilage next time.

| Persistence rule | Gain then loss | Loss then gain |
| --- | ---: | ---: |
| Usually copy one step back | 92.19% | 4.69% |
| Usually copy two steps back | 7.81% | 89.06% |

At fixed risk p, the one-step process redraws with probability 4/32 and
otherwise copies the previous outcome. Its conditional risk is
(4p + 28 × last bad) / 32. The two-step process has risk
(4p + last bad + 27 × earlier bad) / 32. Here p = 384/1024.
The interpretation requires two observations from the same site.
The tests of choices used constructed balances that can include movers or
agents who never experienced either sequence. They do not measure actual
forecast accuracy.

## What changed before the shock?

A positive preference means gathering more often when the *earlier*
harvest was the gain. At 52,800, 55,200 and 57,600, we paired choices in
the agents' factual native circumstances, changing only the synthetic
history in a private copy. Pool the three snapshots per origin, score
missing totals as zero, then weight every origin equally.

| Mild exposure | Eligible pairs | Gather only after earlier gain | Gather only after recent gain | Mean preference |
| --- | ---: | ---: | ---: | ---: |
| One step | 46,561 | 320 | 11,023 | −22.25% |
| Two steps | 48,146 | 8,579 | 382 | +17.02% |

The average shift was **+39.27 percentage points**. Twenty-nine of 32
paired origins shifted in the predicted direction and three shifted the
other way. **21 of 32** moved from a negative to a positive score, three
from positive to negative. The remaining eight included a zero or kept
the same sign. The adjusted two-sided sign p was 0.0000153 for the shift,
0.0126 for earlier-gain preference under two steps, and 0.00527 for
recent-gain preference under one step. These three tests met the planned
joint rule. One one-step population went extinct before the final
observation. Every two-step source was alive at the shock.

The unit of replication is one founder seed. These are separate evolving
populations with common starting conditions. They do not show one agent
changing its strategy within its lifetime.

## Common decision contexts

We took all 15,864 and 16,384 terminal mild-stage controllers respectively
into the [standardized assay](GARDEN.md). Rebuild each added circuit from
its genes with all working state cleared. Present all four possible
orders of signed harvests in 48 common scoring contexts. With two native
scoring backgrounds this required 12,383,232 calls. The denominator for
inference remains 32 origins. Scores are averages over origins and
include zero for the extinct source.

| Native weights | One-step preference | Two-step preference | Mean shift | Wins / losses / ties | Adjusted p for shift |
| --- | ---: | ---: | ---: | ---: | ---: |
| Evolved with each agent | −13.13% | +9.40% | +22.54 points | 27 / 3 / 2 | 0.0000674 |
| Same founder background | −25.03% | +15.18% | +40.21 points | 29 / 3 / 0 | 0.0000204 |

When both sets used identical native weights, only the reconstructed
extra circuits differed within a common case. A preference difference
therefore survived removal of the earlier working state and differences
in native weights. This is a result about inherited response.

The stronger joint rules also required positive effects of the
corresponding gain while the other harvest sign was varied independently.
Under evolved weights, the earlier-gain effect in two was +4.96 points
(adjusted p = 0.0124). The recent-gain effect in one was +13.64
(adjusted p = 0.0850). Under fixed weights the earlier effect was +7.10
(adjusted p = 0.232) and the recent effect was +25.99 (adjusted
p = 0.00391). Neither full joint rule passed. Favoring one order can
involve suppressing gathering under the opposite order.

## Survival in two common futures

The two histories at each origin received exactly the same exogenous
schedule for a given hard test. The calendar restarted in a separate
random stream for each future. Other fields, genomes and working state
carried over. All 768 two-step source windows matched the previous masked
panel. All 32 origins entered the analysis of each cell.

| Mild exposure | One-step hard future | Two-step hard future |
| --- | ---: | ---: |
| One step | 5 survivors, mean 3,019 ticks | 0 survivors, mean 778 ticks |
| Two steps | 0 survivors, mean 772 ticks | 3 survivors, mean 2,341 ticks |

Each survivor count is a count of worlds alive at 72,000. Mean additional
duration is capped at 14,400 ticks. Seven origins showed an advantage of
matching, none favored the opposite and 25 tied. One origin contributed
two successes. Adjusted p was 0.09375 for matching overall, 0.375 for
the one-step future and 1 for the two-step future. None passed.

### One illustrative pair

At index 24, seed 3810240179, each population reached the shock with
512 agents, with mean widths 4.44 and 4.50 units respectively. After
one-step exposure, 1,152 probes favored the recent gain and none favored
the earlier gain in 1,506 comparisons. After two-step exposure the
corresponding counts were 40 and 882 in 1,519 comparisons. In the fixed
background assay the preference scores were −65.85% and +50.26%.

| Exposure | One-step hard future | Two-step hard future |
| --- | --- | --- |
| One step | 424 alive at 72,000 | Extinct at 58,595 |
| Two steps | Extinct at 58,173 | 489 alive at 72,000 |

We selected this sole reciprocal success after inspection for a
[transfer study](TRANSFER.md). It can be replayed as four single paths
with no saved state or other populations. See the [complete panel
commands](README.md#reproduction) for validation.

```bash
a=examples/research/duet/experience/aperiodic
for past in one two
do
  for future in one two
  do
    python3 "$a/cross.py" "case-$past-$future.csv" --one 24 --initial "$past" --future "$future"
  done
done
```

The cross-over was fixed at 8d2b48f and 06e2fdf. The standardized assay
was planned at 163f46b and integrated at 8bc74e8. The earlier clock
experiment was already under way. The two comparison families overlap
and use separate, predeclared multiplicity adjustments. This is evidence
within this model and one set of paired origins.
