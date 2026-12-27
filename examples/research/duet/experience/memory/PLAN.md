# Can a population evolve a comparison from one level?

The [moderate study](../MODERATE.md) supplied the two numbers needed to infer a change. Here each living individual sees only its own raw ending energy after an action. It receives no reading on the tick of its birth. Its next action competes with the unchanged native seven-action controller, which already senses coarse current energy. A newborn receives no hidden state. Nothing labels food, success or risk for the circuit.

## Development record

We reused the four development keys in [explore.py](explore.py) throughout. The following screens are exploratory, including the choice of which result to test first. Every setting has six 2,400-tick source stages and four 3,600-tick challenges. Their common source risk, challenge risk and regular eligibility are 224, 384 and 31. See [cell.hpp](cell.hpp) for the interventions. The new panel doubles the challenge horizon and adds strict eligibility, mutation and mechanism checks.

| Script | Settings | Question |
| --- | ---: | --- |
| [explore.py](explore.py) | 31 | Does greater internal range, bias or readout resolution alone suffice? |
| [links.py](links.py) | 31 | Can small signed weights and restrictions on loops help? |
| [rank.py](rank.py) | 34 | Vary size, centering, mutation and edge threshold with evolving order. |
| [small.py](small.py) | 32 | Can two units work without an order or signed expression? |

We chose the raw two-unit ranked network because the mechanism is identifiable and all four pilots transferred while none survived a repeated current reading. The unconstrained two-unit signed network centered at 32 also merits a separate test. We did not search for an optimum over all architectures. Pilot success rates after screening are unreliable. The longer development replay in [test_single_energy.py](test_single_energy.py) used only pilot origin zero.

## What the architecture supplies

Each unit receives the energy times an inherited coefficient. Its input from the other unit is the other's **previous internal value** times another coefficient, allowed only if its own inherited rank is strictly higher. Equal ranks allow no edge. Each sum clips at ±1,023. Only its sign enters the motor layer at gain 96. Input and link coefficients are the sign of the sum of two alleles. Ranks and motor weights use the full sum. Every locus starts at zero in both copies, including the two rank loci. No unit has an assigned role. The generic genome has 22 loci per copy including two unused self connections. Each copy inherits a single parental copy with per-locus one-step mutation probability 8/1,024 and limits ±3. Native policy and trait loci follow the W32 kernel.

This design deliberately makes subtraction accessible. Write c for the two input weights and A for the expressed link matrix. Before clipping, the two updates yield c times the current level plus Ac times the previous level because A squared is zero. At each census count living carriers of a link, a link transmitting a level, a channel with nonzero c equal to minus Ac and finally such a channel whose seven motor weights are not all identical. With positive raw levels, signed coefficients and sign readout, the alternative sums, constants and copies cannot distinguish a rise from a fall once both readings are available. Silencing only the exact differences should reproduce the actions under repeated latest input, and keeping only those differences should reproduce intact actions. These are consistency checks. An implementation can still be sensitive to startup and clipping. Count failures of the numerical identity in the matched live sample. Selection of a sign, an order and useful actions is open. The space of computations in this experiment is narrow.

## Frozen panel

Run [acquire.py](acquire.py) and [acquire.cpp](acquire.cpp) on 96 previously unused pairs in order, source 1280000013 + 2113i and host 1290000019 + 2143i for i from 0 to 95. Keep all starts, also if extinct. Technical errors can be rerun on identical keys only. Reproduce from this directory with `python acquire.py acquire.csv --jobs 3 > effects.csv`. Use `--score-only` on an existing complete file.

Use the [same family payments and environment](../MODERATE_PLAN.md) with symmetric jungle and local divisor-four waste exchange. Sources run 14,400 ticks with risk 224/1,024, block length eight and eligibility 31, both kinds of mutation active. Transfer all genome classes by identical sampling to 256 fresh host founders per arm, no hidden state. Use risk 384/1,024 for 7,200 ticks. Retain the host and memory across tick 1,800, restart measurements there. If there are no donors, assign failure and zero activity. A late breeder must be born and first become a parent in the last 5,400 ticks. Native segregation and circuit inheritance remain active throughout.

* At eligibility 31 without new mutation compare intact (own), disconnected links (cut), repeated latest reading (same), replacing the earlier reading only at exact difference channels (drop), the converse (keep), replacing only after a nonempty gather (food), replacing after all other actions (other), and zero input (blank).
* At eligibility 60 compare intact and repeated latest without mutation (strict, erased) and with both mutation systems active (ongoing, control).
* Replacements operate at scoring only, reconstructing the two updates from the factual earlier state after two readings from the same individual. Actual stored states continue to update from the single real reading. Disconnected and blank treatments instead alter the update rule from the start.
* Every nineteenth tick in own, cut and strict, reconstruct actual choices after site updates. For a surviving agent with two readings ending at E after a nonempty gather of magnitude A greater than one, compare prior energies E + 1 − A and E + 1 + A. Both must be in bounds and one factual. Hold all native features, past state before these readings and tie breaking fixed. Score the fraction gathering only following a gain minus only following a loss, zero for an empty sample. These pairs are feasible in energy accounting, without requiring the same historical policy to have chosen the earlier gather. Separate symmetric net-change pairs are descriptive. No agent receives an observer's data.

## Fixed analysis

Use 20,000 common resamples of the 96 origin pairs with seed 128781 and two-sided Bonferroni percentile limits at 0.025/9 and its complement. Record all effects with ties and losses. Do not treat probes, descendants or transfers as independent.

1. Test intact survival above half at 31, late breeders over same and over cut, and a positive matched direction at 31. Require all four lower family bounds above zero to claim a majority result with useful memory.
2. Compare late breeders under other minus food. This tests where timing matters, with unequal exposure to the intervention.
3. At 60 test survival above half and late breeders over repeated latest, separately without and with ongoing mutation. Require both lower bounds positive for each corresponding majority claim.

Report the spread of channels and every arm even if these criteria fail. A failure to clear half is compatible with successful independent origins. This experiment alone cannot tell whether evolution needed the ordering constraint, how much ecology matters or whether any lineage will persist indefinitely.
