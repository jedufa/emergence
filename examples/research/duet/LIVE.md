# Do recipients combine the two signs when they actually act?

This exploratory replay revisits the same 96 origins as the [prospective panel](PLAN.md). It asks a narrower question about choices in states encountered during the intact transfer. The counterfactual choices never feed back into the population. The original task, donor sampling, mutation rules and risk remain unchanged.

## What was measured

Every 31 ticks starting at tick 2 of the 1,800-tick test, sample every live agent before action selection. This gives up to 58 snapshots per origin. Require the same individual at the same site at ticks t−2, t−1 and t. A newly occupied slot cannot stand in for its predecessor. Logs count agents without both previous observations under `newborn` and agents with both observations but a changed site under `moved`.

Take the hidden state entering t−2. Recompute the next two updates for all four pairs of A[t−2] and B[t−1]. Keep B[t−2], A[t−1], the genome, every present native input and the action random draw fixed. Each site receives the usual extra waste clearance and site update on a private row before scoring. A joint response means gathering for favorable A and favorable B together, and choosing a different action in **each** of the other three cases. This definition concerns action choice even if a site has no food. It does not require the pair observed at that moment to have been favorable.

The recorded trajectory advances without modification. At each sampled tick, a second native transition exposes the actual actions and food intake. Every action must match the private decision row. The eligible agents' reconstructed states must match both stored hidden states for the factual signs. The next W32 row and lifecycle events must agree byte for byte with the ordinary transition, and food, category and gathering counts must agree. Each replay also checks every field against the original five sequential training stages, both founder probes and intact transfer.

## Results

All **768 records** matched. All sampled factual actions matched and every reconstructed factual history passed. The audit sampled 2,404,143 of 74,938,863 decisions (3.21%). Of these, 54,586 lacked the same agent over the previous two ticks and another 5,190 involved movement. That left 2,344,367 eligible contexts (97.51% of the sample).

The strict four-way pattern appeared in **1,468,423 eligible contexts**. When the observed pair was actually favorable-favorable, these agents made 367,104 gathers, of which 360,698 obtained food. In all 1,101,319 remaining strict contexts, at least one sign was unfavorable and the agent withheld gathering. Counting only the observed gathers would miss that part of the behavior.

| Denominator and weighting | Strict response | Exploratory 95% interval |
| --- | ---: | ---: |
| Eligible decisions pooled | 62.64% | 61.24–63.93% |
| Equal weight for each origin's eligible fraction | 53.25% | 48.13–57.85% |
| All sampled decisions pooled, counting only verified successes | 61.08% | 59.71–62.35% |
| Equal weight for each origin's fraction over all sampled decisions | 51.93% | 46.94–56.41% |

All 96 origins had eligible decisions. The 80 with live donors all survived the transfer, all yielded some joint responses and contributed 98.06% of decisions. Their pooled eligible response rate was 63.90%. The 16 lines without donors received ordinary founders, contributed 46,447 eligible contexts with zero joint responses and died out. Thus the pooled figure gives greater weight to viable lines. Among 753,302 distinct individuals observed in eligible contexts, 660,806 passed at least once (87.72%). Long-lived individuals have more chances to pass. The independent units are origins.

### Energy at the sampled decision

| Energy | Sampled | Eligible | Strict | Strict per eligible | Equal-origin eligible rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Below 32 | 240,088 | 237,949 | 153,475 | 64.50% | 54.55% |
| 32 through 60 | 547,826 | 494,764 | 298,305 | 60.29% | 53.27% |
| Above 60 | 1,616,229 | 1,611,654 | 1,016,643 | 63.08% | 53.11% |

The middle band contains 51,829 of the 54,586 sampled agents without both prior observations. Newborns start with 60 units of energy. Comparisons among these bands are observational. Energy, age and the chance to reproduce are related.

The founder probe found the joint pattern in 469,899 of 2,752,512 standardized contexts (17.07%). It fixed energies between 8 and 56 and began each history with blank memory. Here 68.75% of eligible cases involved energy above 60. These cases also include later generations, accumulated memory and selection within each recipient population. The two percentages answer different questions. Their difference cannot be attributed to energy or to learning in an individual.

### Actual decisions throughout the whole transfer

Across all 74,938,863 decisions, including unsampled ticks and ineligible individuals, agents attempted gathering 14,919,045 times (19.91%). Positive intake occurred on 12,724,622 decisions (16.98%) and negative intake on 1,899,670 (2.53%). A further 294,753 attempts took up nothing.

| Actual signs, A then B | Decisions | Gathers | Gather rate |
| --- | ---: | ---: | ---: |
| Both favorable | 18,744,279 | 12,970,355 | 69.20% |
| Favorable, unfavorable | 18,732,606 | 842,705 | 4.50% |
| Unfavorable, favorable | 18,727,336 | 1,025,823 | 5.48% |
| Both unfavorable | 18,734,642 | 80,162 | 0.43% |

The four-way replay links both signs to a single agent's decision at a fixed present state. It holds that state fixed even if different signs might have changed earlier actions in a whole-world replay. The sampling grid may miss particular temporal patterns. These results establish neither how often unobserved contexts would pass nor the reproductive benefit of each individual decision.

## Reproduce

From this directory with C++20, Python and NumPy, give the reader the complete prospective panel and a fresh output directory.

```bash
python3 live.py /path/to/locked.csv /tmp/duet-live --jobs 2
python3 live.py /path/to/locked.csv /tmp/duet-live --score-only
```

The raw `replay.csv` contains eight panel records and four audit records per origin. The `origins.csv` table separates energy bands for each origin. The `summary.csv` table reports coverage, response patterns, individual counts and both weighting methods. Its GG, GB, BG and BB fields count potential gathers in each counterfactual. The `realized` field counts strict joint contexts when the actual signs were GG. The `consumed` field counts how often those gathers obtained food. The `factual.csv` table uses every recorded decision, including new arrivals and movers. The `intervals.csv` table uses 20,000 percentile resamples of the 96 whole origins with NumPy seed 823000019. Intervals are pointwise and exploratory. The same origin contributes all its related decisions and agents together.
