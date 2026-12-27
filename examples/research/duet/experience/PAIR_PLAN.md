# Can selection discover subtraction from two personal readings?

The [strict level pilot](level/STRICT.md) lost all twelve sources by the fourth training stage. The [balanced transfer test](EARNED_PLAN.md) with a supplied energy-change sign succeeded across all 96 origins. Try the same world with no supplied sign. Give each circuit two numeric inputs, its own energy at the beginning and the end of the completed tick. The experimenter supplies a delay of one step and the centering constant. The units start with no response, no subtraction rule, no information about food or risk and no special action rights.

## Development

Four old starts compared uncentered integers, integers minus 32, centered native bins and integer half-levels minus 16. The number of intact transfers surviving 7,200 ticks was respectively 0, 3, 2 and 2 out of four. Choose integers minus 32. On those three survivors, duplicating the final level eliminated all survival. We also used the first development start to check score replay and selective removal of opposing coefficients. These choices and tests belong to development. Do not mix the four starts into the new cohort.

## Fresh experiment

Freeze this plan and executable before starting 96 paired origins. For i from 0 to 95 the source seed is 1160000027 + 2113i and the recipient seed is 1170000031 + 2143i. Keep all starts, with repeats only for technical failures and identical inputs. Use only the full ecology of [the preceding study](EARNED_PLAN.md). Six stages of 2,400 ticks, the same mutation, three ternary units, 36 zero coefficients per chromosome, symmetric jungle, mass-conserving local waste transport, two 15-unit payments for each 30-unit child and eligibility at 31. No extra waste sink. Ordinary foragers without a donor serve as fallback.

Each update follows the complete tick, after reproduction, for the same surviving individual only. The first reading is energy before action and the second is final energy. Subtract 32 from each. Each unit takes a weighted sum of both inputs and its three recurrent terms, followed by sign. Any nonzero input weights with equal magnitude and opposite signs therefore supply an exact multiple of the change to that unit before its recurrent terms. That identity need not determine the final action, and a count of such units would be insufficient evidence for their use.

Test 7,200 ticks with risk 384/1,024 redrawn every eight ticks at each site with staggered phases. Separate the first 1,800 ticks from the last 5,400 without resetting the agents or ecology. Count only children born and becoming parents in the second window for the primary breeding outcome. Disable new mutations in each recipient except the two continuing arms. Sexual reproduction and inheritance continue.

- Intact, two copies of the final reading, two copies of the first, both zero, both exchanged, and intact with recurrence cut.
- On actual nonempty gathers only, replace the earlier reading by the final one. Distinguish differences observed on other actions.
- For each agent at each update, identify units whose two expressed input weights are nonzero and exactly opposite. In the drop arm duplicate the latest reading only in those units. In the keep arm duplicate it everywhere else. Preserve every recurrent term in both cases. This allows other units to use previous information indirectly.
- Independent hazard every tick with intact inputs.
- Continuing native and circuit mutation with the intact and duplicated final readings.

Sample intact host decisions every nineteenth tick after the native site update. Check that factual replay matches. For a surviving agent with nonzero absolute energy change d after a nonempty gather and current energy E, require E ± d in 1 through 32,767. Hold E, earlier recurrent state and all native inputs fixed. Replace only the earlier reading by E − d and E + d. Count +1 if the agent gathers only in the rising case, −1 if only in the falling case, and zero otherwise. Divide by the total paired decisions in the late interval for each origin, using zero if none. Hypothetical readings need not both be physically attainable.

## Decisions

Use 20,000 common paired resamples of the 96 origins with NumPy default_rng(116147). Take two-sided percentile limits at tails 0.025/11 and 1 − 0.025/11. Positive means the adjusted lower bound exceeds zero, negative means the upper bound is below zero. Otherwise leave direction unresolved.

1. Intact survival minus 0.5.
2. Survival with mutation continuing minus 0.5.
3. Intact late breeders minus the per-origin maximum across earlier alone, latest alone and both zero.
4. Intact minus swapped readings for late breeders.
5. The late controlled action response above versus zero.
6. Intact late breeders minus the result of replacing only on nonempty gathers.
7. Intact late breeders minus drop.
8. Keep late breeders minus duplicate latest.
9. Intact late breeders minus cut recurrence.
10. Intact survival minus independent risk.
11. Continuing late breeders with intact minus duplicated latest.

Require 3 through 6 jointly for functional use of an ordered comparison, additionally 7 and 8 for a contribution from units with the exact difference in their input. Report 1 and 2 separately for reliability, 9 for older state, 10 for predictable environments and 11 for continuing selection. A follow-up coefficient census on the same hosts is descriptive. These tests do not ask whether a network could acquire the delay itself or reproduce the same computation using just one current reading.
