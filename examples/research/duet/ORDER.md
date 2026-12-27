# Does it help to put more early pressure on the farther forecast?

Both streams now require information from at least two ticks in the past. A predicts harm two ticks ahead, B three ticks ahead. There is no supplied delay line. As before we supply the architecture, both sign channels, an ecological hazard and a native forager.

With the slower schedule in longer.cpp only three of 96 treatment rows on four development origins yielded a living recipient. All three used simultaneous risk, a low mutation rate and one of two origins. A further small development screen (depth.py) varied the two hazard strengths in opposite directions. A profile placing more weight on the distant signal produced promising transfers, including on the four-unit controller at mutation rate 2. These small screens are for choosing interventions, with repeated seeds. One old development origin tested the longer output format. Freeze this plan and executable before starting any new origins.

## Design

Use order.py, depth.py and depth.cpp at this commit. Pair 96 origins. For i from 0 to 95 use source 890000021 + 2141i and host 900000011 + 2017i, cycling the same four sign conventions as the [main panel](PLAN.md). Use gain 96, 4 ternary units, all 52 extra coefficients initially zero, and mutation probability 2/1,024 per allele per birth during source evolution. Native mutation remains on at source. Use extra clearance every tick throughout. Keep all starts, including extinct sources. Repeat technical failures with identical inputs.

Hazard numbers give the probability of spoilage for an unfavorable sign per 1,024. Full exposure means food is good exactly when both sign histories are favorable. In each of the first four stages use A = base − skew and B = base + skew. The far profile uses +96, equal uses 0 and near uses −96. Far and near have identical marginal spoilage probabilities at each stage. The equal profile matches the sum of input risks, but has slightly less marginal spoilage because hazards overlap. Neither controls the realized exposure of agents who select where and when to gather.

| Ticks | Base | Skew |
| ---: | ---: | --- |
| 4,800 | 128 | Profile value |
| 3,600 | 224 | Profile value |
| 5,400 | 320 | Profile value |
| 5,400 | 464 | Profile value |
| 3,600 | 672 | Zero for all |
| 2,400 | 1,024 | Zero for all |

Use full-genome transfers into fresh W32 founders, zero hidden state, 1,800 ticks at full exposure with new mutation off and ordinary sexual reproduction. Missing donors give blank circuits and standard genes. Interventions on timing change only the observed stream. Probe the action choice over all three-tick histories at the seven fixed energies of the main panel. B is now the oldest of the three signs. These probes are conditional on blank earlier state. Longer histories might still matter in the field.

## Decision criteria

Evaluate seven paired effects with NumPy default_rng(89911), 20,000 common resamples of 96 whole origins, and two-sided Bonferroni percentile limits at 0.025/7 and 1−0.025/7. The first two test the training design. The remaining five ask whether the far profile can produce dual timing. These are separate claims.

1. Far minus near on intact recipient survival.
2. Far minus equal on intact recipient survival.
3. Far A lag-2 gather response minus the larger absolute response at lags 1 and 3, holding the target B sign favorable.
4. Far B lag-3 response minus the larger absolute response at lags 1 and 2, holding the target A sign favorable.
5. Intact far breeders minus the best within-origin timing control among moving A to lag 1 or 3, moving B to lag 2 or 4, or exchanging the lags of A and B.
6. Same versus the better of replacing A or B with unrelated signs.
7. Same versus cutting feedback.

Require both adjusted lower bounds on 1 and 2 to exceed zero to recommend the far profile over both alternatives. Require all five adjusted lower bounds on 3 through 7 to exceed zero for the timing claim. Report survival fractions separately even if all effects are positive. Report sign directions and ties. Do not equate any success with reliability. All other comparisons are descriptive.
