# Can we avoid the population collapse when the two longer forecasts become essential?

The [longer forecast protocol](ORDER.md) left 89 of 96 sources alive after the fourth stage of the far profile. Only 36 survived the fifth stage and 24 completed the last one. Every one of those 24 established a new population. The main obstacle was acquisition before the final test.

To develop a proposed intervention, use only the first 16 previous origins. Inspecting the early development rows suggested curve 3. It is an additional interval where the older B sign remains more consequential. Evaluate it on independent starts with two time-matched alternatives and the unmodified schedule. This is hypothesis generation, including interim views of the development panel. It cannot provide statistical evidence for the choice.

## Independent design

Freeze this plan and executable before starting 96 new origins with seed 930000023 + 2053i and host 940000027 + 2069i, i from 0 to 95. Use the same four sign conventions as before. Use the four-unit network with both types of mutation on in the sources, rate 2/1,024 for the circuit, gain 96, and extra clearance each tick. Follow the first four stages of the far profile in ORDER.md for exactly 19,200 ticks. Copy that state to each continuation below.

| Curve | Additional ticks | Conditional A / B risk per 1,024 |
| --- | ---: | --- |
| 0, direct | 0 | Skip directly to the shared final sequence |
| 1, flat | 9,600 | 512 / 512 |
| 2, reversed | 9,600 | 592 / 496 |
| 3, farther signal emphasized | 9,600 | 496 / 592 |

All paths then add 3,600 ticks at 672 / 672 and 2,400 ticks at 1,024 / 1,024. Curves 2 and 3 have identical nominal hazard frequency. The direct branch is shorter by design and experiences a different stretch of the random sequence. Only curves 1 through 3 are time matched. No survival filtering or replacement. Technical retries repeat the same origin. Sources that die before transfer contribute standard founders with blank controllers.

Transplant whole genomes from each source into its matched fresh world with both hazards at full exposure for 1,800 ticks. Use no new mutation during transfer tests. Keep all other laws including sexual reproduction. For curve 3, also move A to lag 1 or 3, B to lag 2 or 4, exchange the two forecast horizons, remove recurrent feedback, or change extra clearance. Test replacement of each sign by an unrelated sign in every curve. No intervention can affect the underlying site-time hazard schedule.

## Decisions

Use establish.py, bridge.py and bridge.cpp at this commit. Compute seven differences over the same 96 origins. Use NumPy default_rng(93287), 20,000 common paired resamples, and two-sided family bounds at tails 0.025/7 and 1−0.025/7.

1. Intact recipient survival under curve 3 minus 0.5.
2. Same minus curve 0.
3. Same minus curve 1.
4. Same minus curve 2.
5. Breeding children under curve 3 minus the best of the five retiming controls per origin.
6. Same minus the better of the two unrelated-input controls.
7. Same minus the feedback cut.

Report the majority criterion (1), improvement over the original schedule (2), and the specific advantage over both time-matched alternatives (3 and 4) separately. Each requires positive adjusted lower bounds. For behavioral dependence require positive adjusted lower bounds for 5 through 7. Other outcomes are descriptive, including which stage lost populations. A missed threshold is inconclusive unless the adjusted bound supports the reverse direction.
