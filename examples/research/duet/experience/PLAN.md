# Can an agent use its own experience without an external warning?

## Hypothesis and preliminary work

The earlier tasks supplied two changing signs correlated with future harm. Here neither sign is available to the circuit. Its sole new input is whether the agent's own energy rose, fell or stayed unchanged during the last completed transition. The native policy can still see the ordinary W32 inputs. We ask whether selection yields an inherited change in behavior based on a personal outcome. We separately test how much older state contributes beyond the last transition. No within-lifetime weight updates occur.

The first development screen used five persistence lengths, two mutation rates and four starts. All 40 training cases died at or before the final 50% risk stage. The smaller increases in ladder.py revealed a useful range. For eight-tick blocks, rate 8 and risk 384/1,024 all four transferred populations survived 1,800 ticks, as did their immediate-only controls. Only two succeeded at 512/1,024 in that setting. We used the partial and complete development results to choose the design. Two previous origins rehearsed the new format and action audit. These starts are exploratory.

Freeze this plan and executable before using 96 new origins, source 1070000009 + 2113i and host 1080000021 + 2143i, i from 0 to 95. Retain every start. Repeat a technical failure only with identical inputs.

## Environment and agent

At each site, assign a fixed random phase from zero through seven. For each block of eight ticks draw a new risk value independently by site and block, using a distinct counter domain. The first block can be truncated by the phase. When the site's value falls below the threshold every nonempty gather there is harmful for that block. Full intake still leaves the patch and is added to waste. No action gets the risk bit. No warning, site identity for memory, timer for the hazard or energy bonus for classification is added. Ordinary inputs such as energy level and tick parity remain available.

Observe the agent's own energy *after* movement costs, harvest, rest and any reproduction. Only surviving individuals with the same identity update their three ternary units. No child sees a previous occupant's outcome or acquires its parent's hidden state. An ordinary rest has zero change, and paying a mating fee has negative change. The agent can experience a loss even at a safe site. The second input is always zero. Both chromosome copies of the 36 coefficients start at zero. The three unused second-input weights remain inert. The network supplies offsets for all seven actions at gain 96.

Use the same starting forager, balanced transfer, eligibility 30 and one extra waste removal per site per tick as in [the earlier study](../PLAN.md). Increase risk through 128, 224, 288, 320, 352, 384 per 1,024 for 2,400 ticks each. Native mutation and circuit mutation at 8 per 1,024 are on throughout the 14,400 source ticks. Transplant whole paired genomes to fresh scattered hosts. Missing donors give the normal native founder and blank network. Keep the 256 founders and 512 capacity.

## Tests

Each recipient starts from a copy of the same host state and runs 3,600 ticks. Keep both mutation sources off except in the two continuing arms. Sexual reproduction, recombination and competition continue. Use 384/1,024 risk and eight-tick persistence unless noted.

- Supply the real change sign or replace it by zero, invert it, or independently randomize each nonzero sign while preserving zeros. The latter preserves nonzero event timing only until trajectories diverge.
- Delay all signs by one more tick, remove recurrence (last change still available), or suppress changes only after nonempty gathers. Also measure the converse intervention retaining only those gather outcomes.
- Change persistence to 1, 4 or 16 ticks. At 4 and 16 compare own to zero input. These alter the ecology, not just memory. Also test ordinary cleanup and risk 512 separately in the original persistence regime.
- Repeat real versus zero feedback with both kinds of mutation continuing at their training rates.
- In the primary intact recipient sample decision ticks congruent to 7 modulo 19. Reconstruct the controller inputs after native site updates, and check every sampled action against the actual transition. For surviving identities immediately following a nonempty gather with nonzero energy change, hold the old hidden state and the actual new native state fixed. Recompute the decision after a positive versus a negative sign. Count a switch to gathering as +1, the reverse as −1 and either unchanged decision as zero. Divide by the eligible sample in each origin. Assign zero if no case qualifies. These are controlled input changes, not necessarily physically possible alternate histories.

## Eleven paired effects

Use confirm.py and 20,000 common resamples of the 96 complete origins via NumPy default_rng(107637). Two-sided Bonferroni percentile bounds use tails 0.025/11 and 1−0.025/11. Positive results require adjusted lower bounds strictly above zero. Record wins, losses and ties including missing donors.

1. Intact survival minus 0.5.
2. Intact survival minus zero-input survival.
3. Breeding children minus the larger count under inversion or randomized sign.
4. Mean within-origin signed action change at the sampled live decisions.
5. Breeding children minus suppressing feedback after nonempty gathers.
6. Breeding children minus using just the last change without recurrence.
7. Breeding children minus one extra tick of delay.
8. Survival minus per-tick independent risk.
9. Breeding children under four-tick blocks, real minus zero feedback.
10. Same at 16 ticks.
11. Same at eight ticks with continuing mutation.

Require 2 through 5 together for dependence on signed personal experience. Require 6 separately for an advantage from older hidden state. Require both 9 and 10 for benefit at the two new durations. Report other claims individually. If a family interval spans zero, leave direction unresolved. If wholly negative, report evidence for the opposite direction. A response to a past outcome need not entail planning, a learned world model or open-ended innovation.
