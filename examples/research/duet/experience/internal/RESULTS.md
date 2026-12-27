# A previous energy reading helped even with three ternary units

**With six-unit energy bins, inherited circuits produced 1,193 more late breeders per origin than the same circuits forced to repeat the latest level in their action scores.** The adjusted interval was +216 to +2,288. Removing all recurrent input cost 2,963 late breeders. This design also passed the controlled live choice and immediate intake tests. The experiment detected useful sensitivity to a previous level without a supplied change signal or an imposed ordering of units.

The result has limits. The ordinary native bin passed the recurrence test at risk 384 but missed the repeat test. No design established a reproductive benefit from keeping the previous level specifically after a nonempty gather. Strong arithmetic claims would also go beyond the evidence. Exact ordering was local and uncommon. The [two-unit architecture](../memory/ACQUIRED.md) provides a different kind of evidence through its coefficients.

## What was inherited

We followed the [frozen plan](PLAN.md) on 96 new paired origins. Each circuit started blank and saw one binned ending energy per completed tick plus a constant. Width 8 gives the same information as the native energy feature. Width 6 supplies finer bins with different boundaries. Each of the three simultaneous units stores only −1, 0 or +1. All recurrent links, including self-links, can evolve. No unit has a prescribed function.

Of the 96 donors, 94 at width 8 and 92 at width 6 survived 14,400 ticks of evolution at risk 224 per 1,024. We sampled 256 paired genomes into each fresh host, reset working state, and kept sexual segregation and selection with new mutations disabled. Missing sources left blank founders. Every start enters every mean.

The table reports surviving worlds after 7,200 ticks and mean numbers of offspring born and becoming parents in the final 5,400. Each counted breeder gained energy from food earlier in life. The eligibility threshold exceeded the newborn endowment of 30 in both regimes.

| Width | Risk / eligibility | Intact | Cut recurrence | Repeat latest | Repeat after uptake only | Blind |
|---:|---|---:|---:|---:|---:|---:|
| 8 | 384 / 31 | 72 · 7,507 | 60 · 6,031 | 69 · 7,147 | 70 · 7,049 | 0 · 0 |
| 8 | 320 / 60 | 39 · 2,385 | 42 · 2,811 | 34 · 1,973 | 35 · 1,931 | 0 · 0.03 |
| 6 | 384 / 31 | 70 · 7,613 | 49 · 4,651 | 60 · 6,420 | 64 · 6,759 | 0 · 0 |

Repeat replays the last two circuit updates using the latest observation twice **for this decision only**. It preserves actual stored state and information from earlier updates. Cut removes all recurrent contributions, including any use of history for purposes other than energy changes.

## All planned contrasts

Each entry is the origin mean followed by the family interval. Bold marks a positive adjusted lower bound. Breeder contrasts subtract the named intervention from intact. Previous and joint responses are in percentage points. Intake is the difference in immediate signed food units per eligible decision. The 100,000 paired origin resamples used one two-sided Bonferroni family of 24. Individual 95% limits and win, tie and loss counts are in `effects.csv`.

| Contrast | Width 8 · 384 / 31 | Width 8 · 320 / 60 | Width 6 · 384 / 31 |
|---|---:|---:|---:|
| Breeders over cut | **1,477 [104, 2,851]** | −426 [−1,392, 505] | **2,963 [1,696, 4,324]** |
| Breeders over repeat | 361 [−763, 1,501] | 412 [−381, 1,245] | **1,193 [216, 2,288]** |
| Breeders over repeat after uptake | 458 [−786, 1,698] | 454 [−395, 1,315] | 854 [−224, 2,038] |
| Breeders over blind | **7,507 [6,053, 8,849]** | **2,385 [1,502, 3,334]** | **7,613 [6,061, 9,005]** |
| Previous response | **5.48 [3.31, 7.76]** | **1.22 [0.009, 2.50]** | **7.57 [5.12, 10.10]** |
| Joint response | **3.11 [2.14, 4.16]** | **1.43 [0.81, 2.17]** | **4.66 [3.28, 6.14]** |
| Intake over cut | 0.064 [−0.046, 0.171] | −0.081 [−0.167, −0.008] | **0.210 [0.118, 0.309]** |
| Intake over repeat | **0.182 [0.112, 0.257]** | **0.050 [0.008, 0.099]** | **0.262 [0.177, 0.354]** |

Only width 6 met the joint reproductive criterion. Its repeat contrast had 50 wins, 20 ties and 26 losses. At width 8 and eligibility 60, the previous response barely passed and the immediate intake comparison with cut reversed. Beneficial switches in some contexts can coexist with poor performance elsewhere. We did not test a direct advantage of one width over another. The two eligibility conditions also change the risk level.

## What a live decision revealed

After a nonempty gather of absolute amount A greater than one, current energy E is consistent with prior levels L = E + 1 − A and H = E + 1 + A. We compared gathering after L versus H while fixing E, native inputs, the earlier hidden state and the random key. One replay had to reproduce the actual choice. The alternate history respects the energy equation but may be unreachable in the full world.

The **previous response** counts gather only after a rise minus gather only after a fall. The **joint response** additionally requires a switch in the same direction when the prior circuit reading stays at E and the latest becomes H versus L. The native policy still sees actual E. Each contrast averages within origin over all eligible pairs, including identical bins, then across all 96 origins. Unsupported origins contribute zero.

| Width · risk / eligibility | Origins with pairs | Pairs | Rise only / fall only | Joint positive / reverse | Exact order / reverse |
|---|---:|---:|---:|---:|---:|
| 8 · 384 / 31 | 79 | 1,422,783 | 121,583 / 27,092 | 56,022 / 421 | 13,123 / 53 |
| 8 · 320 / 60 | 68 | 677,021 | 29,104 / 10,163 | 18,158 / 338 | 4,972 / 9 |
| 6 · 384 / 31 | 73 | 1,387,958 | 158,066 / 14,432 | 89,264 / 223 | 22,891 / 77 |

These pooled counts overrepresent large surviving populations. The recurrence-cut probes yielded zero prior-level switches across 2,819,121 eligible pairs. At width 6 the one-decision repeat changed the gather decision in 102,494 eligible contexts and the cut in 264,470. Gross intake uses the actual stock, site risk and individual uptake limit. It excludes movement, maintenance, reproduction and all future consequences. The supplementary [forced-gather test](uptake_check.cpp) matched all 1,558 unilateral kernel trials in four snapshots of one development world.

For the descriptive **exact order** test, all nine combinations of L, E and H must agree with gathering on increases and declining on decreases, with the same response on all three ties. At width 6, 1,131,104 contexts had three distinct bins. Only 2.02% of those matched increasing order. At least one such context occurred in 68 origins. The grid can detect local ordering without demonstrating a general subtraction algorithm.

We also applied a standardized grid from empty state to every sampled founder before host selection. Across 172,032 contexts per width, exact increasing versus decreasing matches numbered 1,177 versus 160 at width 8 and 686 versus 77 at width 6. At least one increasing match occurred in 87 and 80 origins, respectively. These probes show that some local order responses arrived with the genomes. The live samples additionally reflect state, survival and selection in the recipient.
## How to reproduce

The [frozen plan](PLAN.md) and simulator are at commit `979ed1d4f7adbe39a0d479c3dadd2d34e32e4675`. We ran the fresh panel from its archived tree with g++ 14.2.0, Python 3.14.11 and NumPy 2.3.5. The supplementary table script and forced-gather regression were added separately. From this directory use an empty output directory and keep assertions enabled.

```sh
out=$(mktemp -d)
python -m pytest -q test_internal.py test_uptake.py
python screen.py "$out/screen.csv" --jobs 2 > "$out/screen-summary.csv"
python compare.py "$out/development.csv" --development --jobs 2
python compare.py "$out/compare.csv" --jobs 2 > "$out/effects.csv"
python tables.py "$out/compare.csv" > "$out/tables.csv"
```

To score archived evidence, point `out` at the directory containing the CSVs, append `--score-only` to the simulation commands and direct the summaries to new files. The tables include zero fields for probes that do not apply. The original screen and subsequent development check share 144 donor and transfer rows. All demographic and harvest counters match on these rows. The live replay probes differ by design.
