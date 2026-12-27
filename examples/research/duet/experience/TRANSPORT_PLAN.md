# Can self-observation work without supplemental waste removal?

The earlier [transport experiment](../RECOVERY.md) moved waste locally and eliminated the extra sink in a task with supplied predictive signs. The [energy feedback study](PLAN.md) instead withholds the warnings and lets agents sense their own change in energy after action. Test the combination independently. Two old development origins rehearse the new output. The new origins are disjoint from all earlier work. The separate personal-feedback confirmation is already in progress.

Freeze the code and this work plan before starting the new cohort. For i from 0 to 95 use source 1090000011 + 2113i and recipient 1100000023 + 2143i. Keep all starts, including extinct sources, repeating technical failures only under identical inputs.

## Design

Use the feedback study's six stages of 2,400 ticks, eight-tick local risk blocks and all other initial settings. No additional sensory channel or direct classification reward. Every source starts with both copies of all 36 circuit coefficients at zero. Repeat each origin under ordinary decay, the previous additional sink, and conservative four-neighbor exchange with divisor four before ordinary decay. The transport code checks conservation exactly. It changes local environmental conditions.

Cross the three source environments with the same three recipient environments. Transplant genes alone, using standard founders with blank circuits if there are no donors. Run at risk 384/1,024 for 7,200 ticks. Switch off both types of new mutation, keeping sexual reproduction and recombination. Score the first 1,800 and last 5,400 ticks separately. A late breeder must be born and become a parent in the last interval. At the boundary, resident ages, energy, circuit state, feedback information and ecological state continue.

For transport at both stages, add the following recipient tests.

- Zero the energy-change input, reverse it or randomly reassign nonzero signs. Also remove recurrence while retaining the last sign.
- Allow native and circuit mutation (8 per 1,024 for each circuit coefficient) to continue with the actual change sign or with zero input.
- Raise minimum mating eligibility from 30 to 31, 61 or 100. At 61 also run the zero-input control. The cost remains 30 from each parent and 60 for the child. At 61 a newborn must acquire energy to qualify, even if it never moves and spends nothing on upkeep. Eligibility changes do not directly alter newborn endowments. These are recipient interventions after training with eligibility 30.

## Analysis

Use transport.py with 20,000 common paired bootstrap samples of the 96 origins from NumPy default_rng(109631) and two-sided Bonferroni percentile limits at tails 0.025/9 and 1−0.025/9. Score each result only if the corresponding adjusted lower bound exceeds zero. If an interval spans zero, direction is unresolved. A wholly negative interval supports the opposite direction.

1. Survival at 7,200 under transport throughout, minus 0.5.
2. Same survival minus ordinary decay throughout.
3. Training effect against ordinary training with transport in both recipients.
4. Recipient effect against ordinary recipients with transport in both sources.
5. Intact late breeders minus the best within-origin result of zero, reversed and randomized feedback.
6. Same minus the last-sign-only control.
7. Survival with mutation continuing minus 0.5.
8. Late breeders with mutation continuing, real minus zero feedback.
9. Late breeders at eligibility 61, real minus zero feedback.

Require tests 2–4 together for an advantage from transport at both stages. Claim evidence for transfer without an extra sink only alongside its absolute success count, late reproduction and feedback dependence (5). Report 6 separately for evidence about older memory. Tests 7–8 concern persistence during continuing mutation. Test 9 concerns the stricter threshold. All other comparisons are descriptive. This design does not isolate the effect of spatial transport from the additional native decay that moving waste can enable.
