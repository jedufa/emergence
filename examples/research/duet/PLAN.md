# Can W32 combine two independent forecasts in a single action?

## Work plan and prior information

The last study evolved use of one two-tick forecast. Test whether a population that first experienced one hazard can acquire a second association, preserve a useful response to the first, and combine them within individuals. Test inheritance in unselected founders before further experience. Then measure dependence on each input and identify which genetic components must travel together. After this panel, investigate why some combinations fail and whether more distant histories are accessible. All CPU work here is independent of the running week GPU study.

The system supplies two local input streams, a three-unit ternary network, W32 foraging and an externally designed conjunction of hazards. This is a task of integrating two independent predictions into one foraging decision. It does not show two independent motor skills, within-lifetime learning, evolution of the architecture or open-ended innovation.

Two development screens (72 and 96 inputs, each sharing four origins) and a 12-origin rehearsal informed this protocol. The initial screen had seven surviving sources and no successful network-only transfer. Gentler risk changes and transmitting both native and circuit genes helped. In rehearsal, eight intact recipients survived both hazards, six with the network and native policy alone, none with the network alone. Both hazards from the beginning with a different schedule yielded ten. Treat this as design information only. No claim that sequential exposure is best. Freeze this plan and executable before starting the new seeds.

## Prospective panel

Use the model.hpp, probe.hpp, panel.cpp and panel.py in this commit. For i from 0 to 95 use source 840000041 + 2179i and recipient 850000067 + 2069i. Cycle the good signs through (++), (−+), (+−), (−−). Use all 96 paired origins. No replacement or filtering for survival. Repeat technical failures with identical inputs. There are 40 records per origin including repeated observations, controls and snapshots.

Each site has two independent random binary signs per tick. The signs available for decisions at tick t have passed through a simultaneous recurrent update by t−1. A signal A from two ticks earlier and B from one tick earlier forecast whether gathering at their site is harmful now. The two independent hazards each apply with the listed probability conditional on the corresponding unfavorable sign, each probability expressed per 1,024. The actual depletion and energy benefit or cost are applied once. With both hazards at 1,024 only a quarter of sign pairs predict good food. The controller has no gate, site tag, explicit clock for either hazard, protected wiring, error signal or classification reward. The native inputs, including tick parity, remain available.

The 256 scattered W32 founders have the same energy-sensitive policy as the delay study. Each unit can read both signs and all three previous states. All seven action scores receive finite adjustments of 96 times a weighted sum of previous hidden states. The 36 extra coefficients are sums of two signed copies and start at zero. Newborns inherit one whole network copy from each parent. Each coefficient per copy changes by ±1 with probability 8/1,024, clipped at ±3. Native mutation, reproduction, recombination and balanced energy transfer remain enabled. As in the previous training condition, one extra unit of existing waste is removed per tick wherever present.

| Stage | Ticks | Sequential A / B | A alone | Both from start |
| --- | ---: | ---: | ---: | ---: |
| Warm | 3,600 | 256 / 0 | Shared state | 128 / 128 |
| First | 2,400 | 640 / 0 | Shared state | 288 / 288 |
| Add | 3,000 | 576 / 288 | 576 / 0 | 448 / 448 |
| Rise | 3,000 | 704 / 576 | 704 / 0 | 704 / 576 |
| Hard | 2,400 | 1,024 / 1,024 | 1,024 / 0 | 1,024 / 1,024 |

B is visible from the start in all three lines. Early donors are sampled after First. Late donors are sampled after Hard. Never choose donors by performance. Transfer sampled diploid genomes with replacement into the same fresh host for each origin. Keep the two native components (policy and traits) and the circuit from the same donor individual unless an intervention omits them. Missing donors give blank circuits and standard founder genes. A failed transfer can still produce baseline births. Report donor availability. Hidden state, age, resources and position never transfer.

Run recipients for 1,800 ticks with both types of new mutation off and ordinary sexual reproduction still enabled. Use full exposure and extra clearance every tick except in stated controls. Alter inputs only, keeping hazard schedules fixed by time and site. For the timing controls A requires lag 1 or 3, B requires lag 0 or 2. Lag 0 is inaccessible because the decision precedes the update. The other three controls give accessible but mistimed forecasts. Also report single-hazard environments, removal of recurrence, complete or partial withdrawal of extra clearance, component transfers and the concurrent schedule.

## Action measurement before recipient selection

Test all 256 fresh founders. Hold present inputs and the action random draw fixed. Enumerate the 64 possible three-tick histories of two signs at each of seven energies from 8 to 56 in steps of eight. Each founder has 112 groups, each group containing four sign combinations at the two target lags with the other four sign bits unchanged. Joint success in one group requires gathering in exactly the favorable-favorable case and withholding in all three others. This is within one individual at one fixed present state. Divide group counts by 28,672 per origin. A majority agent passes more than 56 groups. Differences at each tested lag are favorable minus unfavorable gather probability with the other stream's true target favorable. The grid weights deliberately give hungry states substantial influence. These are potential decisions, not observed field frequencies.

## Decision rule

Measure the following paired differences. Breeders are distinct children born in the test window that themselves became parents during the window. Take every maximum within each origin.

1. Early A action difference at lag 2 minus the larger absolute difference at lags 1 and 3.
2. Same for late A.
3. Late B difference at lag 1 minus the larger absolute difference at lags 2 and 3.
4. Late B minus early B at lag 1.
5. Late joint success fraction minus the better of early and late A-only training.
6. Late full transfer survival with both hazards minus transfer from the matched A-only line.
7. Same minus early transfer.
8. Late full transfer breeders minus replacing A by unrelated signs.
9. Same for B.
10. Same versus the best of the four timing controls.
11. Late full transfer survival minus better survival of the circuit alone or the native genome alone.

Use 20,000 percentile bootstrap resamples of complete origins, NumPy default_rng(84377), common indices. Adjust all eleven two-sided intervals together at tails 0.025/11 and 1−0.025/11. Require a positive lower bound on 1–10 for the combined task claim. The separate genetic complementarity claim requires 11. Preservation here means a still functional, timing-specific response. Report the magnitude lost versus the original A task separately. Test no equivalence claim. Report directions by sign pair, extinct starts, action effects and all unsuccessful comparisons. Remaining analyses are exploratory.
