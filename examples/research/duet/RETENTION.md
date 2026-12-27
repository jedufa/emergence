# When a forecast stops paying

**After A stopped paying and B remained useful, every living donor population tested under ordinary mutation showed a weaker inherited response to A and a stronger response to B.** This happened in both studies. All of these populations reached the 512-agent cap during withdrawal. Yet many no longer produced a surviving population when their genes were transferred to fresh founders and both hazards returned.

Interrupting new circuit mutation preserved more successful transfers than interrupting new native mutation. Periodic exposure helped relative to complete withdrawal or an early block. **The evidence for an advantage from spacing itself was inconclusive** once the timing of the first and last exposures and the mean exposure time were matched.

## What was measured

Both CPU studies start with the [sequential two-forecast task](PLAN.md). A2 refers to the A sign from two ticks earlier, B1 to the B sign from one tick earlier. At full exposure, food is safe only when both forecasts at the current site are favorable. After 14,400 ticks, each source is copied into matched treatments for another 6,144 ticks. Both sign streams remain visible even when the associated hazard disappears. All arms retain extra waste clearance every tick.

The two tests of retention ask different questions.

- **Fresh transfer.** Sample 256 whole diploid genomes with replacement into a new population. Transfer the native policy, traits and recurrent circuit together. Reset working memory, age and ecological history. Before selection in the recipient, measure the potential actions of every founder. Then run both hazards at full exposure for 1,800 ticks with both types of new mutation off.
- **Continuing source.** Restore both hazards in the original population for 1,800 ticks with ordinary and circuit mutation on. This population retains its history, residents and surroundings. A comparison with transfer mixes differences in population size, sampling, ecological state, working memory and opportunities for adaptation.

An origin includes the donor and all its matched branches. The prespecified analyses keep every origin. A missing donor supplies standard founders with a blank circuit. The two studies used disjoint origins and balanced sign conventions. Neither measures forgetting by an individual.

The action grid tests 64 three-tick histories at seven energies for each founder. For A2, compare gather probability under a favorable versus unfavorable A2 with B1 favorable. For B1, hold A2 favorable instead. A joint pass requires one agent to gather only for the safe pair when the two signs are varied through all four possibilities in the same context. Each founder has 112 such contexts. These are potential choices under equal weighting, independent of how often the conditions arise in a live world.

## Withdrawal across 80 origins

The [withdrawal protocol](ABSENCE.md) was fixed at [28100b0](https://github.com/jedufa/emergence/commit/28100b062dc731facce670574b316c6b338efa2e). Of 80 starts, 66 had a living donor at the split and 64 yielded a surviving transfer before the intervention. All 66 donors remained alive in all eight conditions.

| Exposure during withdrawal | Fresh survivors / 80 | Continuing survivors / 80 | Mean A2 effect, pp | Mean B1 effect, pp |
| --- | ---: | ---: | ---: | ---: |
| Both hazards | 66 | 66 | 33.72 | 36.70 |
| B only | 23 | 51 | 8.29 | 52.09 |
| A only | 33 | 56 | 48.94 | 9.69 |
| Neither | 14 | 36 | 18.68 | 25.64 |
| B only, no new mutations | 64 | 66 | 16.72 | 39.46 |
| B plus weak uniform A | 50 | 63 | 14.81 | 46.09 |
| B plus front-loaded A | 46 | 59 | 11.88 | 47.38 |
| B plus pulses of A | 60 | 66 | 18.96 | 42.01 |

Uniform A imposed a quarter chance of spoilage given an unfavorable A sign. Front-loaded A imposed full risk for the first 1,536 ticks. Pulses imposed full risk for the first 128 ticks of each 512-tick period. These schedules matched the sum of A risk probabilities. Actual harvest costs could still differ.

In both contrast tables, effect means first condition minus second in **percentage points**. The endpoint is fresh survival unless specified. Each table uses its own 95% family of two-sided Bonferroni percentile intervals, with the same 20,000 draws of whole origins across comparisons within that study. Wins, ties and losses count origins.

| Prespecified comparison | Effect | Family interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| Both vs B only | +53.75 | +37.50 to +70.00 | 43 / 37 / 0 |
| Both vs A only | +41.25 | +26.25 to +57.50 | 33 / 47 / 0 |
| Both vs neither | +65.00 | +48.75 to +78.75 | 52 / 28 / 0 |
| Both vs B only, A2 response | +25.44 | +19.78 to +31.19 | 65 / 14 / 1 |
| Both vs A only, B1 response | +27.01 | +21.37 to +32.83 | 65 / 14 / 1 |
| B only without new mutations vs B only | +51.25 | +35.00 to +67.50 | 41 / 39 / 0 |
| Uniform vs B only | +33.75 | +18.75 to +50.00 | 28 / 51 / 1 |
| Pulses vs B only | +46.25 | +30.00 to +62.50 | 37 / 43 / 0 |
| Pulses vs front | +17.50 | +3.75 to +31.25 | 16 / 62 / 2 |
| Pulses vs uniform | +12.50 | 0.00 to +26.25 | 12 / 66 / 2 |
| Pulses vs B only, joint pass rate | +6.64 | +4.24 to +9.28 | 59 / 14 / 7 |
| Pulses vs B only, continuing survival | +18.75 | +7.50 to +32.50 | 15 / 65 / 0 |

Eleven intervals excluded zero. The adjusted lower limit for pulses versus uniform was exactly zero. The pulses also ended much later than the front-loaded block, motivating a separate test of recency.

## Timing and mutation across 96 new origins

The [spacing protocol](SPACING.md) was fixed at [67e4ef6](https://github.com/jedufa/emergence/commit/67e4ef6e50716e09d294a55c3f43eaa4696cddf4). At the split, 76 donors were alive and 75 fresh transfers survived. B remained fully active in every intervention. The last three rows below suppress specified sources of new mutation while A is absent.

| A exposure or intervention | Donors after intervention / 96 | Fresh survivors / 96 | Continuing survivors / 96 |
| --- | ---: | ---: | ---: |
| Full throughout | 76 | 76 | 76 |
| None, B only | 76 | 40 | 63 |
| Twelve pulses | 76 | 71 | 76 |
| Two blocks at the ends | 74 | 74 | 74 |
| Short first and last pulses, long middle block | 76 | 71 | 76 |
| One recent block | 73 | 72 | 73 |
| Final pulse alone | 76 | 50 | 74 |
| Front-loaded block | 76 | 59 | 70 |
| Weak uniform risk | 76 | 63 | 76 |
| Neither mutation source active | 76 | 75 | 76 |
| Circuit mutation off | 76 | 75 | 76 |
| Native mutation off | 76 | 42 | 69 |

Pulses, ends and middle each supplied 1,536 ticks of full A risk. All three matched the first and last exposed ticks, mean timing and final 384 ticks without A. Middle also matched the first and last pulse durations. Recent matched total exposure and the last exposed tick. Last supplied only the final 128-tick pulse.

| Prespecified comparison | Effect | Family interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| Pulses vs B only | +32.29 | +17.71 to +46.88 | 32 / 63 / 1 |
| Pulses vs front | +12.50 | +2.08 to +25.00 | 14 / 80 / 2 |
| Pulses vs recent | −1.04 | −9.38 to +7.29 | 3 / 89 / 4 |
| Pulses vs ends | −3.12 | −10.42 to +3.12 | 1 / 91 / 4 |
| Pulses vs middle | 0.00 | −8.33 to +8.33 | 4 / 88 / 4 |
| Pulses vs last | +21.88 | +9.38 to +36.46 | 23 / 71 / 2 |
| Pulses vs uniform | +8.33 | −1.04 to +18.75 | 10 / 84 / 2 |
| Recent vs front | +13.54 | +4.17 to +25.00 | 13 / 83 / 0 |
| Both mutation sources off vs B only | +36.46 | +21.88 to +51.04 | 35 / 61 / 0 |
| Circuit mutation off vs B only | +36.46 | +22.92 to +51.04 | 35 / 61 / 0 |
| Native mutation off vs B only | +2.08 | −12.50 to +16.67 | 13 / 72 / 11 |
| Circuit mutation off vs native mutation off | +34.38 | +20.83 to +48.96 | 33 / 63 / 0 |
| Same comparison, A2 response | +5.67 | +2.52 to +9.26 | 55 / 20 / 21 |

**Spacing did not meet its decision rule.** Both pulses versus ends and pulses versus middle needed positive lower bounds. Neither did. Only five and eight pairs, respectively, differed in survival. The intervals still allow meaningful differences. Recent beat front and pulses beat last. Recency matters here, and a single final pulse did not capture the full benefit. The results leave several ways of arranging the same total exposure viable.

**The mutation comparison met its two-part rule.** Preventing new circuit mutations gave better transfer survival and a stronger A2 response than preventing new native mutations. Turning off both or turning off only circuit mutation each gave 75 transfers, with two discordant origins. The equal totals do not establish equivalence.

Stopping mutation leaves the existing weights functional. Offspring still receive one network chromosome from each parent. Segregation, recombination of native blocks, selection and random demographic change continue. The intervention changes the supply of variants and their subsequent sorting. These aggregate records cannot identify individual causal substitutions or distinguish drift from selection at particular loci.

## Exploratory check of what the probes predict

Here only, restrict the comparison to donors alive after 6,144 ticks with B active and A risk withdrawn. The purpose is to distinguish a weak response from a missing donor. Every one of these donors had 512 living agents. Transfer still failed in 43 of 66 and 36 of 76 cases. Of the 64 and 75 successful transfers measured before withdrawal, 41 and 35 lost that ability under the matched test. No previously failed transfer became successful.

| B-only cohort | Both survived | Fresh only | Continuing only | Both failed |
| --- | ---: | ---: | ---: | ---: |
| Withdrawal, 66 living donors | 22 | 1 | 29 | 14 |
| Spacing, 76 living donors | 40 | 0 | 23 | 13 |

In every origin in these two cohorts, the post-withdrawal founders showed weaker A2 and stronger B1 responses than the pre-withdrawal sample. Mean A2 fell from 36.00 to 10.04 pp and from 36.95 to 9.12 pp. Mean B1 rose from 36.37 to 63.14 pp and from 33.30 to 63.10 pp. The share of founders passing more than half of the 112 joint contexts fell from 10.48% to 2.11% and from 9.66% to 1.78%.

Even when both kinds of new mutation were disabled, A2 weakened in 62 of 66 and 69 of 76 pairs, while fresh survival remained high. These probes compare samples of inherited behavior in fresh founders. A weaker measured response does not itself establish loss of the underlying circuitry.

The table reports the probability that a successful origin scores higher than a failed one, giving half credit for ties (area under the ROC curve). A value of 0.5 corresponds to chance ranking. Each column uses the same fixed-grid founder measurements, with a different survival outcome.

| Predictor | Withdrawal fresh | Withdrawal continuing | Spacing fresh | Spacing continuing |
| --- | ---: | ---: | ---: | ---: |
| A2 before withdrawal | 0.706 | 0.506 | 0.713 | 0.614 |
| A2 after withdrawal | 0.840 | 0.766 | 0.715 | 0.696 |
| A2 after minus before | 0.460 | 0.588 | 0.371 | 0.484 |
| B1 after withdrawal | 0.496 | 0.265 | 0.619 | 0.432 |
| Joint pass fraction | 0.771 | 0.627 | 0.699 | 0.672 |
| Share of founders passing a majority of contexts | 0.887 | 0.743 | 0.811 | 0.777 |

The **share of consistently responsive founders** ranked fresh outcomes well in these samples. Mere presence of one such founder still occurred in 21 of 43 and 15 of 36 failed transfers. Real histories and energies in W32 need not occur as often as equal weighting on the grid assumes. The grid also omits population interactions and future changes in genotype frequencies.

A simple A2 threshold illustrates the limits. In the first cohort, choose the smallest observed cutoff maximizing sensitivity plus specificity for fresh survival. A score of at least 3,056 out of 28,672, or 10.66 pp, identified 16 of 23 successes and correctly rejected 36 of 43 failures. Applied unchanged in the second cohort it identified only 17 of 40 successes and rejected 26 of 36 failures. At this same threshold only 25 of the 63 surviving continuing populations in the second cohort would have been recognized. These diagnostics were devised after the studies. They establish no universal cutoff or reliable difference between ranking metrics.

## Reproduction

[retention.py](retention.py) reads the two raw CSVs without running worlds. It reconstructs the comparisons in protocol order, checks them against the original reducers, and computes the diagnostic above. Run from this directory with the path containing `absence.csv` and `spacing.csv`.

```bash
python3 retention.py /tmp/duet
```

The independent reduction matched all 25 stored effects, adjusted intervals and win, tie and loss counts. The original protocols specify seeds and exposure windows. The separate bootstrap seeds were 86837 and 91477. Treat the two families separately and keep the additional prediction analysis exploratory.
