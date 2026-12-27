# Two hazards, one decision

A population first acquired a useful response to sign A from two ticks earlier. When an independent sign B also became useful, some individuals evolved a decision that depended on both past signs. We measured the same individual's action in all four counterfactual histories. Transferring the evolved genes into a fresh population preserved the response with no new mutation.

**80 of 96** starting worlds yielded a successful transfer. All 16 losses occurred before transfer. All 80 available donor populations produced surviving recipients. In matched hosts, replacing either stream with unrelated signs left **zero** survivors. A newer signal still arrived on every tick at every site.

This is evidence for combining predictions in one action. It leaves open whether distinct motor skills, an independent second task, adaptation within a lifetime or continued increases in complexity can arise. The environment makes the conjunction useful. The recurrent architecture, both sign channels, an initial energy-sensitive forager and extra waste clearance are provided. The weights and paths are acquired by inheritance, mutation and selection.

## How we got here

All numbers below come from the CPU research build. The running GPU week tests a different model with a supplied memory mechanism. No GPU outputs enter these comparisons.

1. The [single-sign study](../delay/RESULTS.md) found that extra waste removal and moderate early exposure made it possible to discover a response to a sign two ticks ago.
2. Keep the energy and harvest rules. Charge the cost of a spoiled harvest if either hazard applies, with independent signs and separate exposure probabilities. Food is safe on one quarter of site-ticks at full exposure. A food classifier earns no direct reward. New coefficients start at zero. Transmit whole copies of the network alongside the native genome. The network has no direct access to either hazard, the age of a cue, or a remembered location.
3. In the first screen seven of 72 training inputs survived the hard stage. None of their circuit-only transfers survived. The next screen used a gentler schedule. Of 96 inputs, 24 sources lived, 23 full transfers survived and no circuit-only transfer survived. Each screen reuses four starts across treatments including width and forecast lead. They do not give independent estimates of frequency.
4. A 12-origin rehearsal isolated the roles of the native policy, physical traits and network. Eight full transfers survived. Six survived with policy and circuit. No circuit-only transfer survived. This informed the [prospective protocol](PLAN.md), committed at [53ddbad](https://github.com/jedufa/emergence/commit/53ddbadc3d27ca27fa80a3fbb3eebf1cc0774204) before using its 96 new origins.
5. The same 96 origins then supplied the [counterfactual replay](LIVE.md) and the component interventions below. The [withdrawal study](ABSENCE.md) and follow-up [spacing study](SPACING.md) each use new origins. A [further test](ORDER.md) moves B to three ticks back, beyond A.

## The 96-origin prospective result

A and B refer to separate streams, with independent mapping of signs to good and bad. The first 6,000 ticks attach risk to A alone. The following 8,400 ticks introduce B and end with both hazards at full strength. Each of the 96 origins includes its own copied control histories, donor samples and recipient environments. All recipient tests last 1,800 ticks with mutation off, although selection and genetic recombination continue. Missing donors start their matched hosts with ordinary genes and blank networks. Some of these hosts have offspring before dying. The combined endpoint counts every start.

| History or intervention | Surviving recipients / 96 | Mean breeding children |
| --- | ---: | ---: |
| Early donors, tested on A | 96 | 6,648 |
| Early donors, tested on both | 0 | 316 |
| Equal duration of A-only selection, tested on both | 1 | 438 |
| Sequential selection, tested on both | **80** | **6,059** |
| Replace A by unrelated signs | 0 | 363 |
| Replace B by unrelated signs | 0 | 354 |
| Cut feedback | 0 | 373 |
| Change A from two ticks to one | 1 | 423 |
| Change A from two ticks to three | 0 | 360 |
| Change B from one tick to zero, inaccessible before action | 0 | 340 |
| Change B from one tick to two | 0 | 351 |
| Both hazards from the beginning with a gentler start | 79 | 6,028 |

The A-only transfer survivor was source 840085022. The mistimed A survivor was 840095917. Keeping both exceptions matters. With simultaneous and sequential exposure there were 13 wins and 12 losses for sequential selection. No reason emerged to prefer sequential exposure on survival alone.

All eleven predeclared effects had positive adjusted lower bounds. Positive means the difference favored the first condition. Family intervals are two-sided Bonferroni percentile intervals from 20,000 common resamples of the 96 complete origins. All sign-pair averages had the same direction. Within-world maxima in comparisons 5, 10 and 11 make the comparator deliberately strong.

| Endpoint | Mean difference | Family interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| Early A vs greatest absolute neighboring response | 42.6 pp | 37.9 to 46.9 | 95 / 0 / 1 |
| Late A vs its neighbors | 27.5 pp | 21.8 to 33.2 | 80 / 16 / 0 |
| Late B vs its neighbors | 26.7 pp | 21.6 to 31.9 | 80 / 16 / 0 |
| B response, late minus early | 29.5 pp | 24.1 to 35.2 | 89 / 0 / 7 |
| Four-case success vs better of early and A-only | 13.8 pp | 10.1 to 17.7 | 78 / 0 / 18 |
| Survival vs A-only selection | 82.3 pp | 70.8 to 92.7 | 79 / 17 / 0 |
| Survival vs early selection | 83.3 pp | 71.9 to 92.7 | 80 / 16 / 0 |
| Breeders vs unrelated A | 5,696 | 4,901 to 6,382 | 80 / 16 / 0 |
| Breeders vs unrelated B | 5,704 | 4,906 to 6,391 | 80 / 16 / 0 |
| Breeders vs best of four alternative timings | 5,609 | 4,794 to 6,315 | 80 / 16 / 0 |
| Survival vs better of circuit alone and native genome alone | 83.3 pp | 71.9 to 92.7 | 80 / 16 / 0 |

## A single individual can combine both forecasts

For each pre-selection founder, change only the two relevant past signs in an otherwise fixed history. Count a strict success only if that agent gathers for the one safe pair and withholds for each of the other three. This rules out attributing the response of two specialists to one agent.

Across 24,576 founders and 112 fixed contexts each, the strict fraction rose from 2.65% to 17.07%. At the late snapshot 2,440 individuals met the rule on a majority of contexts, across 77 origins. Cutting feedback reduced strict successes to zero. The first channel's lag-two response disappeared under the cut, while a lag-one response to B remained possible through direct input.

Real histories and energies have a different distribution. The [live decision audit](LIVE.md) replayed 2,404,143 sampled actions. After requiring the same agent on the same site for the two preceding ticks, 1,468,423 of 2,344,367 eligible cases passed the strict four-way counterfactual. This is 62.64% pooled and 53.25% averaging the 96 origin fractions equally. Blank-founder probes start with zero older state and weight all histories and energies equally. The live audit uses actual states selected by the trajectories. Neither number is the percentage of agents that always solve the task.

## What retention costs

The first skill weakened. A specificity fell from 42.6 to 27.5 percentage points. The matched A-only line ended at 50.7. On the original A task, dual-trained donors produced 5,500 breeding children per start versus 6,292 for A-only training. Restricting to the 80 surviving sequential donors reverses that comparison to 6,456 vs 6,286. The latter is a survivor comparison.

In those same 80 origins, remove B risk but leave its signs visible. With favorable A, dual-trained recipients gathered in 69.8% of opportunities with favorable B and only 6.9% with unfavorable B. Both were safe. The A-only recipients gathered in 44.4% of either group. This persistent use of an irrelevant sign cost harvesting opportunities. Mean net harvest was 924,828 against 995,631. Inherited responsiveness can be useful and inflexible at the same time.

## A network needs the right background

The frozen test transferred sampled genes without the donor's age, location, energy, hidden state or stockpile. The subsequent exploratory component replay reproduced the donor hard endpoint and four matched component-transfer records in every origin, then changed only specified parts of the founder genotype. All results retain all 96 origins.

| Transferred material | Survivors | Interpretation |
| --- | ---: | --- |
| Native genome alone | 0 | The ordinary policy has no signal input |
| Circuit alone | 0 | Even a 23.0% strict probe rate did not ensure establishment |
| Circuit and native physical traits | 0 | Keeping the original action policy failed |
| Circuit and evolved action policy | 40 | Some backgrounds work with the original physical traits |
| Circuit, evolved policy and only uptake trait 2 | 80 | Matched whole-genome survival |
| Whole transfer except uptake trait 2 | 53 | Other traits could sometimes compensate |
| Whole transfer | 80 | All available sources established |

Circuit-only transfers elicited a stronger fixed-grid joint response than full transfers, yet 36.8% of their nonempty gathers were spoiled compared with 13.0% after full transfer. Lowering the independent founder tendency to gather helped. Holding the circuit unchanged and moving the native gather setting from +32 to +16, 0, −16, −32 and −48 gave 0, 3, 51, 68, 76 and 79 survivors respectively. The negative values are deliberate interventions outside the usual founder range. A setting of −48 subtracts 320 from the gather score relative to +32. This makes favorable evidence more important. No proof follows that the evolved policy used exactly that adjustment. Several changes can substitute for one another. See the [fresh-host controls](bias/PLAN.md).

## The ecology still matters

The full genome gave 80 surviving transfers with one extra unit of waste removal per tick, 16 with one every fourth tick and zero with ordinary cleanup. The earlier recommendation of every fourth tick was for a different task and for continuing populations after adaptation. It cannot be carried across to founding new populations facing two hazards. In this experiment we supplied the additional environmental recovery. A behavioral replacement for it remains an open problem.

## Follow-up

The [founder bias analysis](bias/README.md), [retention studies](RETENTION.md), [longer forecasts](DEPTH.md), [transport comparison](RECOVERY.md) and [agreement experiment](AGREEMENT.md) test different parts of this result. The [personal feedback study](experience/RESULTS.md) removes both external warnings.
