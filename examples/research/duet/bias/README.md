# Do transplanted circuits need a different gather policy?

Changing one native gather intercept let 79 of 96 populations survive with only the transplanted circuit. Every standard circuit-only recipient died. The cautious founders still needed both informative inputs and feedback. In the 80 origins with available donors, replacing either input with noise left the rest fraction close to 75% but eliminated survival. Simply waiting more often cannot account for this result.

## What changed

The [component screen](../components.cpp) selected the −48 setting on the original hosts. The [follow-up design](PLAN.md) was fixed before the new hosts ran. Every source was already studied. The independent variation here comes from the new host and its donor sample. We kept every matched start, including the 16 missing late donors, which received default genes and empty circuits.

The ordinary W32 founder gather score before the neural adjustment is 128 − 32 × floor(energy / 8) at positive energies. The cautious setting subtracts 320 from this score by changing only the two identical native gather intercept alleles from −12 to −22. The names +32 and −48 are threshold parameters in the component screen. Negative energy is never required to gather. Enough support from the circuit still makes gathering win. Without that support, a cautious founder rests. The choice of this threshold is an imposed intervention.

All arms share the same fresh host, placement, true hazards and donor sampling keys within origin. Only the unrelated-input controls substitute independent signs at the controller. Even there the energy consequences use the true signs. Cutting feedback leaves both current inputs and the direct outputs intact. Both kinds of new mutation are off. Recombination, segregation and selection remain active.

Rest matters twice in W32. It refunds the base metabolic cost, and only resting pairs are eligible to reproduce. Each partner gives 30 energy and the child receives 60. All-rest founders can produce descendants by redistributing their starting energy without obtaining any new food. Each agent can take at most 512 actions. We count each breeding child once, and separately count children born from tick 1,024 onward that in turn reproduce before tick 1,800.

## Matched outcomes on fresh hosts

The old hard-stage and four original transfer records matched for every origin. The fresh sample repeated the original count of 79 cautious survivors. Origin 840037084 now failed and 840132960 now survived. Each survivor ended at 512 agents and produced at least 3,396 distinct breeding children born during the last 776 ticks.

| Fresh recipient | Survived / 96 | Mean breeding children | Mean late breeding children |
| --- | ---: | ---: | ---: |
| Standard circuit +32 | 0 | 591 | 0 |
| Cautious circuit −48 | **79** | **6,676** | **2,917** |
| Blank −48 | 0 | 1,434 | 0 |
| Unrelated A −48 | 0 | 585 | 0 |
| Unrelated B −48 | 0 | 569 | 0 |
| Both unrelated −48 | 0 | 499 | 0 |
| Feedback cut −48 | 0 | 628 | 0 |
| Full transfer | 80 | 6,074 | 2,719 |
| Circuit, native policy and uptake | 80 | 6,561 | 2,849 |
| Ordinary cleanup, standard +32 | 0 | 488 | 0 |
| Ordinary cleanup, cautious −48 | 2 | 1,387 | 36 |
| Ordinary cleanup, full transfer | 0 | 677 | 0 |

All 12 prespecified family bounds were positive. Survival versus each of the six controls increased by 82.3 percentage points [70.5, 92.7]. Mean extra breeding children and 95% family bounds were as follows.

| Control subtracted from cautious | Difference | Family bounds | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| Standard +32 | 6,085 | 5,375 to 6,702 | 96 / 0 / 0 |
| Blank | 5,242 | 4,472 to 5,900 | 79 / 16 / 1 |
| Unrelated A | 6,091 | 5,206 to 6,835 | 80 / 16 / 0 |
| Unrelated B | 6,107 | 5,219 to 6,853 | 80 / 16 / 0 |
| Both unrelated | 6,178 | 5,279 to 6,931 | 80 / 16 / 0 |
| Feedback cut | 6,049 | 5,174 to 6,792 | 80 / 16 / 0 |

Every blank recipient rested on every decision and obtained no food. Their substantial early reproduction ended in extinction by tick 728. This demonstrates why breeding counts on their own can be misleading here. Under ordinary cleanup the two surviving cautious populations ended with 14 and 391 agents. Long-term persistence in that setting is unresolved.

## Decision mechanism

Use just the 80 living donors to inspect what the inherited circuit did. On the fixed initial grid of energies and histories, a cautious founder gathered on 90.60% of favorable pairs versus 96.35% at +32. On the other three sign pairs, the gather rate dropped from 32.02% to 8.11%. The fraction of matched sets where a single founder gathered **only** on the favorable pair rose from 27.51% to 69.51%. This precedes experience or selection in the recipient.

The realized choices below include all decisions in each arm until extinction or tick 1,800. These are descriptive pooled frequencies. They also reflect changes in energy, population composition and duration.

| Available-donor arm | Rest | Gather on safe pair | Gather on unsafe pairs | Spoiled among nonempty harvests | Net harvest per decision |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard +32 | 64.57% | 86.97% | 16.89% | 36.21% | +0.360 |
| Cautious −48 | 75.72% | 87.06% | 2.35% | 7.42% | +0.797 |
| Unrelated A −48 | 75.04% | 44.02% | 16.59% | 53.05% | −0.057 |
| Unrelated B −48 | 74.90% | 43.92% | 16.83% | 53.43% | −0.064 |
| Both unrelated −48 | 75.76% | 22.46% | 22.42% | 74.94% | −0.447 |
| Feedback cut −48 | 75.68% | 45.85% | 15.59% | 50.49% | −0.008 |
| Full transfer | 79.20% | 70.35% | 3.47% | 12.80% | +0.859 |
| Circuit, policy and uptake | 78.89% | 71.74% | 3.41% | 12.42% | +0.882 |

Net harvest is positive intake minus the amount spoiled. Each non-rest action costs at least one unit of energy. Subtracting just that base debit leaves about 0.006 per decision at +32 and 0.554 at −48, before extra movement costs and other losses. A full transfer obtains 5.79 units per nonempty harvest on average, compared with 3.98 for the cautious transfer. Similar survival can accompany different foraging strategies. The study supports a role for the match between network output and native decision thresholds. It does not show that the full transfer evolved this particular bias.

## Reproduction

From the repository root, use g++ with C++20 and Python with NumPy. Supply the original [panel](../panel.py) and [component](../components.py) outputs. Choose a new output directory. The run uses two CPU workers by default. The panel used the model header from the original frozen two-sign study (commit `53ddbad`). The subsequent optional native mutation ablation is unused here.

```bash
LOCKED=/path/to/locked.csv
PARTS=/path/to/parts.csv
OUT="$HOME/w32-duet-bias"
P=examples/research/duet/bias
python3 "$P/run.py" "$LOCKED" "$PARTS" "$OUT"
python3 "$P/score.py" "$LOCKED" "$OUT" > "$OUT/effects.csv"
python3 "$P/score.py" "$LOCKED" "$OUT" --table > "$OUT/summary.csv"
python3 -m pytest -q "$P/test_bias.py"
```

The runner validates source and original-host matches before saving new results. It saves live slot bits immediately before each recipient transition and reads actual decisions from the serial kernel afterward. This counts movers, deaths and reused slots exactly once. A second check compares total gather actions to the four hazard cells. The late reproduction tally uses the next agent ID at tick 1,024 and both parent IDs in subsequent birth events.

The raw table has one row per origin and arm. `ticks` stops at extinction. Probe fields are zero where probes were omitted, identified by `ctx=0`. Summary rows give all 96 followed by the 80 with living donors. Counts are averaged by origin. Action and harvest shares pool the relevant observations. Missing denominators produce empty fields.

SHA-256 of `hosts.csv` (1,152 data rows) is `52bf351b7085e83788cb248f3331706f5cfc3456e4241358a7d88c8bc1d4c9c4`. SHA-256 of `effects.csv` is `67f9c7bfc469c49e847de36965860ef5fc682b7404f85246c937172ab45def5c`.
