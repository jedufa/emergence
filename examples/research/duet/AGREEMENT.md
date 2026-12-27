# When one sign reverses the meaning of the other

**In 31 of 96 starts, an evolved individual gathered for both matching pairs and withheld for both mismatches at a fixed energy, across every possible prior input history.** In 29 starts the same individual could do this across the full tested energy range. The decisions used A from two ticks earlier and B from one tick earlier.

At full exposure either sign alone is uninformative. If the earlier A was favorable, the decision should follow B. If A was unfavorable, it should reverse. Each site receives fresh independent signs every tick. Testing the four cases on one agent at identical native inputs rules out an explanation based solely on a mixture of two specialists.

We supplied a choice of two unit responses, including an operation that discards the sign of a weighted sum and keeps its magnitude. The choice at each unit, the weights, the delays actually used and the connections to actions evolved. The result says nothing about inventing a new mathematical operation. The task, architecture and supportive ecology were designed.

## How we found the effect

1. **A misleading success.** On four development origins repeated across 48 treatments, 32 intact transfers survived. All 32 made over 90% of their safe-pair gather attempts in just one of the two safe cases. No founder passed the four-way decision on a majority of short contexts. The first experiment varied mutation, early pressure and four extra intercepts.
2. **Alternative activations.** The next 64 cases varied what four mutable loci did, retaining the same starts. One case yielded six founders above the majority threshold. Nonzero detection, dropping negative outputs and choosing which half of the response to use were among the options.
3. **Strength and upkeep.** Two more screens each tested 40 inputs, branching each three ways after training. Extra upkeep on three of four ticks eliminated every transfer. A graded magnitude response at a fixed unit and later a switchable version gave frequent joint responses. One promising case had 189 of 256 founders passing in a majority of short contexts. It came from the development set.
4. **Fresh test.** We committed the [protocol and decision criteria](AGREEMENT_PLAN.md) at [cc4e46e](https://github.com/jedufa/emergence/commit/cc4e46e9566799422c9ee26f6909752e642e6bdf) before using the 96 new origins. Each origin tested four circuit types, with a second period of evolution with or without extra upkeep. The primary condition used switchable magnitude with upkeep. The standard transfer carried genes and no working state to 256 fresh founders. New mutation was disabled in recipients. Recombination, reproduction and all seven actions remained available.

## Information in the network and its use in action

After 33,600 source ticks, these rows use upkeep in both the final training branch and the 1,800-tick test. The additional charge was one unit before action on two of four ticks after a gentler onset. The table keeps every start. Missing donors supplied ordinary founders with a zero circuit.

| Profile | Living sources | Surviving transfers | Origins with a decodable state | Exact at ≥1 energy | Exact at all 7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1. Fixed ternary | 40 | 35 | 39 | 0 | 0 |
| 7. Magnitude in a fixed unit | 59 | 57 | 52 | 36 | 32 |
| 9. Switchable magnitude | 53 | 51 | 50 | 31 | 29 |
| 12. Switchable signed amplitude | 49 | 44 | 49 | 0 | 0 |

An origin counts if at least one sampled founder qualifies. In a *decodable* state every reachable hidden state used after at least two inputs always corresponds either to a safe or to an unsafe history. This permits an arbitrary lookup from hidden state. An *exact action* requires the agent's own action competition to produce the answer.

Profile 12 had 11,532 founders whose hidden states distinguished safety, yet none used the information exactly in action. Profile 9 had 11,342 decodable founders, 2,707 exact at one or more energies and 1,712 exact at all seven. Resetting just the four switch loci left 10,823 decodable, with zero exact actions and 19 surviving transfers. These counts include 24,576 founder draws per profile, including related and sometimes identical genotypes. They are not independent replicates.

The symmetry of the signed networks helps explain this difference. Negating the entire input history negates their hidden state starting from zero. The circuit score changes are linear and reverse too. To gather on both opposite safe histories, the native part alone must favor gathering at the chosen energy under the fixed tie rule. The same alternative action cannot then defeat gathering on both opposite unsafe histories. Different competitors could in principle do so. Magnitude gives both opposite histories a way to increase the same score. This is a representational advantage specific to this decision.

## Exactness and survival are different endpoints

For each founder we started at zero and followed every reachable transition until the set closed. Each unit takes at most seven values. From each reachable state we appended all 16 endings of two sign pairs. Whenever the same end state could mean either safe or unsafe, exactness was impossible. We then used the actual native action comparison at energies 8, 16, 24, 32, 40, 48 and 56. This covers all integer energies 8 through 63 at the frozen native inputs. Age, tick parity, site and other inputs were fixed. A moving agent can hold signs from a previous site.

The primary profile had 29 origins with both an exact founder and a surviving transfer, 2 with an exact founder but no survival, 22 survivors without an exact founder and 43 with neither. Exact origins occurred under all four sign conventions (8, 6, 9 and 8 in assignment order). No transfer survived replacement of either sign with noise, any of the four timing changes, or the recurrence cut. Losing the switch left some surviving specialists or approximate solutions. Eight origins actually produced more breeding children after the reset.

## Prospective estimates

| Effect | Mean | Family interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| Exact at any energy vs ternary | +32.3 pp | 18.8 to 45.8 | 31 / 65 / 0 |
| Same vs signed amplitude | +32.3 pp | 18.8 to 45.8 | 31 / 65 / 0 |
| Same vs reset | +32.3 pp | 18.8 to 45.8 | 31 / 65 / 0 |
| Short-grid joint decisions vs better signed alternative | +16.6 pp | 9.2 to 24.6 | 34 / 60 / 2 |
| Exact vs no extra upkeep in training | +3.1 pp | 0 to 9.4 | 3 / 93 / 0 |
| Exact vs fixed magnitude | −5.2 pp | −26.0 to 15.6 | 22 / 47 / 27 |
| Survival above 50% | +3.1 pp | −11.5 to 16.7 | 51 / 0 / 45 |
| Breeders vs best unrelated input | +3,652 | 2,685 to 4,591 | 53 / 43 / 0 |
| Breeders vs best mistiming | +3,646 | 2,683 to 4,585 | 53 / 43 / 0 |
| Breeders vs cutting recurrence | +3,687 | 2,713 to 4,637 | 53 / 43 / 0 |
| Breeders vs resetting the four switches | +2,173 | 1,309 to 3,081 | 44 / 44 / 8 |

The predeclared inherited-relation and reproductive-dependence tests passed. A majority of all new starts surviving, a specific advantage from charging upkeep, and superiority over a fixed magnitude unit remain unresolved. The family intervals use 20,000 common paired resamples across eleven effects. Sparse discordances and the earlier search limit interpretation. Means include every origin. The three identical exact comparisons share the same 31 positive origins.

## Reading the data

In compare.csv, activation is the profile number. Cost −1 denotes shared initial evolution through 19,200 ticks, then 0 and 2 distinguish training forks. The free host never pays supplementary upkeep. The intact host pays on two of four ticks. The probe rows contain the 16 gather masks with bits for GG, GB, BG and BB in that order. Mask 9 is the exact short-grid agreement decision, measured on 112 contexts per founder. The exhaustive test is separate. The fields decodes, any, all and bins count decodable founders, exact founders at any or all energies, and passing founder-energy pairs. Active counts nonzero summed switch loci at founder level even for inert profiles. Widest is the largest number of distinct end states after at least two inputs among tested founders.

The exploratory agreement.csv uses offsets 0 or 4 for absence or presence of mutable intercepts. For activation.csv, pressure.csv and slope.csv subtract one from the profile number to obtain DUET_ACTIVATION in model.hpp. Additional exploration includes fixed units and switchable clipping. These searches reused four starts. Equal row counts are not evidence of independence.
