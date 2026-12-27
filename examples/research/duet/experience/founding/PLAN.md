# Can offspring earn another 30 units when the requirement starts at founding?

The [moderate study](../MODERATE.md) trained with mating eligibility 31, then tested 60 in a fresh host. This panel instead varies eligibility from the first source tick. Every parent contributes 15 and every child receives 30. A child must gain at least 30 before its first payment under the 60 rule.

## Freeze and scope

Freeze this plan, compare.py, run.py, compiler.py, founding.cpp, payments.hpp and their shared serial dependencies before running the new cohort. For i from 0 to 95 pair source 1260000011 + 2111i with host 1270000031 + 2179i. Run every path on every pair. Keep extinct starts. Repeat technical failures with unchanged inputs. Score the complete panel once.

Four older pairs from the eligibility screen informed the [pilot](PILOT.md). At risk 224, raising eligibility to 60 eliminated every source with the original forager. Changing the native starting gather cutoff to 64 restored many early first payments. Those four sources still died before tick 4,800. Pilot variants informed an additional constant-risk condition of 128. This lower risk addresses a separate question.

## Source interventions

All paths use the paired, centered readings from [the moderate protocol](../MODERATE_PLAN.md), three recurrent units starting at zero, gain 96, native mutation on and circuit mutation at 8 per 1,024. Full genomes remain heritable. Symmetric jungle dynamics, divisor-four conservative local waste transport and ordinary clearance apply throughout. Each site holds its unannounced harvest outcome for eight ticks. Six 2,400-tick measurements cover 14,400 ticks at the same risk. All probabilities in the table are per 1,024.

| Path | Eligibility | Starting gather cutoff | Original 256 balances | Source risk |
| --- | ---: | ---: | --- | ---: |
| standard | 31 | 32 | Native | 224 |
| strict | 60 | 32 | Native | 224 |
| adjusted | 60 | 64 | Native | 224 |
| policy | 31 | 64 | Native | 224 |
| strict30 | 60 | 32 | 30 | 224 |
| adjusted30 | 60 | 64 | 30 | 224 |
| mild | 60 | 64 | Native | 128 |
| mild30 | 60 | 64 | 30 | 128 |

Native founders start with 160 to 191 units except two with 300. Only the original source founders receive the intervention on balances and the gather intercept. At an unchanged slope the initial gather score minus rest is `32 × (cutoff/8 − floor(energy/8))` over the founding range. Rest wins ties. A blank forager starting at 30 with cutoff 32 cannot rise above 34 before mutation. The initial maximum uptake is four, and a gather costs one. At cutoff 64 this barrier is removed. All initial policies remain open to mutation.

## Transfers and accounting

Every fresh host has the same native founder reserves, risk 384 and eligibility 60, including those from reduced-reserve sources. Sample whole genomes from the source with replacement. An extinct source leaves the host with standard blank founders. For inference require both a living source at tick 14,400 and a living intact host at tick 7,200 for successful transfer. Set transfer breeder outcomes to zero for absent donors. Retain all host observations in the data.

With both mutation processes off compare paired readings, the latest reading duplicated, and duplication only for units with equal and opposite nonzero input weights. With both mutation processes on compare paired and duplicated readings. Sexual inheritance continues. Score the first 1,800 and remaining 5,400 ticks separately. A late breeder must be born and become a parent in the final window.

In the first source window distinguish children of two original founders from all other births. Every such direct child must complete its life before tick 1,024 given the native age cap. Track the successive counts that reached the required balance, rested while eligible, had a neighboring eligible opposite-sex resting candidate, and paid for a first child. A candidate need not be reciprocal and reproduction also requires space. In every window independently account for the signed intake and action costs of agents born in that window up to first payment. Reconcile native ages, identifiers, before and after balances and the study's breeder count. Track original founder payments separately.

## Ten paired comparisons

Use the following differences per origin, retaining zeros and ties. Compute means and two-sided Bonferroni percentile intervals at tails 0.025/10 and 1 − 0.025/10. Use NumPy default_rng(126771) for 20,000 common resamples of the 96 whole origins with replacement. A strictly positive adjusted lower bound supports the named direction. A negative upper bound supports a reversal. Otherwise leave the effect unresolved. All other analyses are descriptive.

1. Source survival cost of stricter eligibility under the original policy, standard minus strict.
2. Fraction of direct children ever making a first payment, adjusted minus strict. Assign zero if no direct children.
3. Source ticks alive capped at 14,400, adjusted minus strict.
4. Remaining source survival cost under the higher cutoff, policy minus adjusted.
5. Adjusted intact transfer success without new mutation minus one half.
6. Effect of risk reduction on intact transfer success without new mutation, mild30 minus adjusted30.
7. Mild30 intact transfer success without new mutation minus one half.
8. Mild30 late breeders without new mutation, intact minus the better of full and selective duplication within each origin.
9. Mild30 intact transfer success with mutation continuing minus one half.
10. Mild30 late breeders with mutation continuing, intact minus duplication.

Require 1 and 2 for a cost at the old cutoff with a first-generation improvement under the new cutoff. Evaluate 3 and 4 separately for duration and remaining source losses. Test 5 addresses transfer after the requested constant risk of 224. Test 6 cannot identify a universal optimum. Require 7 and 8 together for a majority of transfers with dependence on the earlier reading under the milder source treatment. Require 9 and 10 together for the corresponding claim during continuing mutation. No comparison requires survival past 7,200 host ticks.
