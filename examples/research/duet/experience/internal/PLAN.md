# Does an evolved ternary circuit need the preceding energy level?

Freeze this protocol, code and tests before using the 96 new origins. This is a separate follow-up to the [earlier single-reading study](../level/PLAN.md) and [moderate two-reading study](../MODERATE_PLAN.md).

## Development choices

We screened four reused origins only, with donor seeds 1050000013 + 2111i and host seeds 1060000019 + 2179i, i from 0 to 3. We tried bin widths 8, 6, 4, 12, 16, 24, 2, 3 and 1, each at transfer risks 384, 320 and 288 per 1,024 and eligibility thresholds 31 and 60. The development replay probes used symmetric changes of the observed absolute size. The prospective probes below account for metabolism. We checked them on the same four starts.

We retain the native bin width 8 at 384/31 as a reference. None of its intact hosts survived 384/60. We chose the intermediate risk 320 at 60 and also kept width 6 at 384/31 because the latter combined three surviving origins with a promising reproductive difference. These choices used the outcomes. Means count every start.

| Width | Risk | Eligibility | Intact survivors | Late breeders intact | Cut | Repeat | Repeat after uptake | Blind |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 384 | 31 | 3/4 | 8,341.75 | 5,237.75 | 10,932 | 8,304.75 | 0 |
| 8 | 320 | 60 | 3/4 | 4,498 | 2,898.25 | 3,880.25 | 3,427.25 | 0 |
| 6 | 384 | 31 | 3/4 | 8,647.25 | 4,272 | 5,501.75 | 5,373.75 | 0 |

At width 6, a single donor gave 10,991 of the total 12,582 additional breeders over repeat. That donor's prior-level directional response was negative. The development study cannot resolve whether a helpful response scales to independent origins.

## Frozen worlds and controls

Use i from 0 through 95, donor 1220000033 + 2113i and host 1230000037 + 2143i. Pair all designs within origin. Keep failed starts and repeat technical failures using the original keys.

Each width has its own evolutionary history. Supply one reading of ending energy E per completed tick of an individual, plus a constant one. The reading is floor((E − 32)/width) capped above at 139. Width 8 reproduces the native energy feature plus 12. Width 6 supplies a different and finer quantization. No previous reading, difference, sign, site risk or intake goes to the controller. All three units update simultaneously by taking the sign of their weighted inputs, including the three previous ternary states. Newborns start with zero hidden state. All 36 circuit loci per chromosome start at zero in the original donor founders. The seven action scores receive the usual adjustments at gain 96.

Each donor evolves for six windows of 2,400 ticks at fixed risk 224 per 1,024 and eligibility 31, with native mutation and circuit mutation at 8 per 1,024 per locus for the latter. Keep site-specific phases and eight-tick hazard blocks, symmetric jungle and divisor-four waste exchange without extra removal. Each parent pays 15 and the newborn receives 30. The birth still requires meeting the host's eligibility threshold in the native kernel. Check that each counted breeder gained energy from food earlier in life.

Transfer an equal-probability sample of 256 entire genomes with replacement into a fresh host, with empty working state. Empty donors leave standard blank-circuit founders. Keep segregation and sexual reproduction, disable both sources of new mutation, and start all arms of a width from identical copies. Run each of the three combinations in the table for 7,200 ticks.

| Arm | Operation |
|---|---|
| intact | Normal inherited circuit |
| cut | Remove the recurrent contributions at every update. Keep the latest observation and bias |
| repeat | In the score calculation, replay the last two updates from the actual earlier state using the latest observation twice. Preserve the actual stored state |
| after | Apply repeat only when the immediately preceding action took nonzero food, including spoiled food |
| blind | Replace the energy observation by zero and keep the bias and recurrence |

Both replay arms use normal scores until there are two consecutive updates by the same individual. These are experimental interventions. The intact world gets no such auxiliary history.

## Live decision tests

Use the final 5,400 ticks for all inferential contrasts. Count unique agents born and becoming parents in this window. A late extinction can leave a nonzero breeder count. Save the first 1,800 ticks and final survival descriptively.

In intact and cut hosts sample ticks congruent to 7 modulo 19. Check shadow actions and signed intake against the actual kernel after site updates. Include decisions with at least two completed updates of the same identity and a preceding absolute harvest A greater than one. The gather costs one unit, so the two prior energies giving the same current E are L = E + 1 − A and H = E + 1 + A. Require both in 1 through 32,767. The factual replay must reproduce the real action and state. Other histories are possible under this energy equation alone. They need not be reachable in the complete world.

Hold the earlier state, native policy inputs, current native energy, key and site fixed. Write G(a,b) for the gather indicator after replaying two circuit readings at levels a then b.

- **Previous sensitivity** is G(L,E) − G(H,E). The recurrence cut must give zero.
- **Joint response** gives +1 if the previous sensitivity and G(E,H) − G(E,L) are both +1. It gives −1 if both are −1, otherwise zero. The second test changes only the latest circuit input, leaving native energy fixed.
- **Immediate signed intake** compares the factual gather decision with a one-decision cut and separately with replay G(E,E). Multiply each gather-indicator difference by the signed food available at the site. With sole occupancy, a gather stays in place and would receive the minimum of stock and the trait-specific uptake limit, signed by current site risk. Attacks change health. This is gross intake only. It omits movement, maintenance, reproduction, changes in later actions and survival.

For each measure divide by all eligible sampled decisions of that origin, including identical bins and empty current sites. Use zero if none qualify. This keeps unsupported origins in the average. The contexts are still selected by prior survival and actions.

Record descriptively whether all nine G values over L, E and H implement strict or weak increasing order, with a consistent result on the three ties. Also record reversed order. Require three distinct encoded levels. A match is local to this state and triplet. Separately test all 256 inherited founders before host selection from empty state at E = 12, 20, 28, 36, 44, 52 and 60 with hypothetical A = 6. These grids do not establish arithmetic subtraction over the whole energy range.

## Decisions

For each of the three combinations compute the following eight origin-level contrasts in order.

1. Intact minus cut late breeders.
2. Intact minus repeat late breeders.
3. Intact minus after late breeders.
4. Intact minus blind late breeders.
5. Intact previous sensitivity.
6. Intact joint response.
7. Immediate signed intake advantage over cut on the intact trajectory.
8. Immediate signed intake advantage over repeat on the intact trajectory.

Use 100,000 common resamples of the 96 whole origins, NumPy default_rng(122853). Report individual 95% percentile limits and one family of 24 two-sided Bonferroni percentile intervals at tails 0.025/24 and 1 − 0.025/24. Require a positive adjusted lower bound for each positive conclusion. A negative upper bound indicates reversal. Otherwise leave the direction unresolved.

Require 1, 2 and 4 together for reproductive dependence on both recurrence and the immediately preceding level. Require 3 separately for an advantage from leaving scores intact after uptake. Require 5 and 6 for directional use of both readings in the same live decisions, and 7 or 8 individually for the corresponding immediate intake benefit. Separate evidence on these measures cannot identify a unique cause of long-term reproduction. Survival, exact grid matches and founder responses are descriptive. No direct comparison between widths or joint changes of risk and eligibility is planned.
