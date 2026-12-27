# Local matches enabled reproduction. The route to higher risk mattered.

The [prospective panel](PLAN.md) used 48 matched origin sets. No founder
had an energy-dependent foraging rule. The experiment supplied a synchronized
two-action clock, the opportunity to inherit the same schedule locally,
a balance sensor, growth mutations and a particular ecology. The results
apply to that setup. They do not demonstrate discovery of the clock or
establishment from arbitrary random networks.

## Establishment at low risk

Near and far started with exactly the same policy multiset within each
mating type. In each arm 496 of 12,288 founders alternated rest and gather.
Near put 247 matching pairs side by side in the designated slots, at least
one in each world. Far had two such pairs in just one world.

| Reached by the specified time | Near | Far | Near with only the latest balance |
| --- | ---: | ---: | ---: |
| Some nonfounder became a parent by 2,400 | 48 | 1 | 48 |
| Alive at 57,600, still mild | 47 | 1 | 47 |
| Alive at 72,000, direct hard test | 8 | 0 | 0 |

All denominators are 48. The one far world that reached 57,600 had zero
designated matches. Other neighbors can meet and reproduce. The designated
count is a placement diagnostic, and cannot identify the particular
couple responsible. Restricting history from birth left the near mild
survival count unchanged. Its cost appeared under the harder condition.

## Give the population the same time at different risks

The same 47 near worlds were alive before the split. Every row below
includes the lost origin. The numbers are worlds still alive.

| Near path | Before hard | Hard window 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct | 47 | 10 | 9 | 8 | 8 |
| Direct, restrict history at split | 47 | 0 | 0 | 0 | 0 |
| Extra mild wait | 47 | 13 | 12 | 12 | 12 |
| Rising risk | 21 | 20 | 20 | 20 | 20 |
| Rising risk, restrict history at peak | 21 | 0 | 0 | 0 | 0 |

The six rising windows ended with 47, 47, 47, 45, 28 and 21 worlds.
The rise killed many worlds earlier. At the final matched time it retained
all 12 survivors of the flat-wait path and eight others. This is **20/48**
after the rise versus **12/48** after an equally long mild wait. The
paired advantage is 16.7 percentage points with a family-adjusted interval
of 4.2 to 33.3. The exact sensitivity check below tempers that result.
The 8/48 direct result also has a different finish time.
The rise changes selection, demographics and the site fields together.

## The older input mattered, with mixed responses

At peak, restricting history to one balance removed every survivor. That
intervention replaces older readings at every decision. It can disrupt
many behaviors at once. It does not isolate a particular gain detector.
In the last peak window, 12 origins favored gathering after a gain in the
matched one-decision replay, eight showed the opposite net direction and
28 had no probes. The signed average over all 48 was +0.1377. Its adjusted
lower bound was −0.0012. **None of the five directional choice tests
passed the frozen family criterion.** Counting 310,731 individual peak
probes as independent replications would conceal this uncertainty.

For a descriptive example of the split, origin 10 had 14,661 favorable
switches and zero reverse switches out of 15,965 final peak probes.
Origin 43 had five favorable and 3,007 reverse switches out of 10,131.
Both populations continued breeding. A matched input perturbation measures
local sensitivity. The altered history need not have occurred naturally.

## All 16 contrasts

Means and two-sided Bonferroni percentile bounds from 20,000 common origin
resamples. Survival and descendant differences are proportions. Breeders
are distinct agents born and reproducing in the last hard window. Choice
is the signed switching fraction per origin with zeros for absent probes.

| Contrast | Mean | Family bounds | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| Nonfounder parent, near − far | .9792 | [.8958, 1] | 47 / 1 / 0 |
| Mild survival, near − far | .9583 | [.8542, 1] | 46 / 2 / 0 |
| Mild survival, near − .5 | .4792 | [.3958, .5000] | 47 / 0 / 1 |
| Direct survival, near − far | .1667 | [.0417, .3333] | 8 / 40 / 0 |
| Direct survival, near − recent | .1667 | [.0417, .3333] | 8 / 40 / 0 |
| Direct survival, intact − short | .1667 | [.0417, .3333] | 8 / 40 / 0 |
| Direct breeders, intact − short | 819.56 | [137.71, 1682.83] | 8 / 40 / 0 |
| Peak survival, intact − blind | .4167 | [.2083, .6250] | 20 / 28 / 0 |
| Peak breeders, intact − blind | 2074.35 | [1052.83, 3177.86] | 20 / 28 / 0 |
| Survival, peak − later | .1667 | [.0417, .3333] | 8 / 40 / 0 |
| Breeders, peak − later | 863.44 | [183.48, 1723.52] | 16 / 28 / 4 |
| Choice, late source | .0297 | [−.0165, .1004] | 17 / 2 / 29 |
| Choice, direct | .0801 | [−.0123, .2059] | 6 / 40 / 2 |
| Choice, peak | .1377 | [−.0012, .2987] | 12 / 28 / 8 |
| Choice, rise − flat | .0215 | [−.0226, .0757] | 26 / 2 / 20 |
| Choice, peak − later | .0359 | [−.0478, .1504] | 10 / 28 / 10 |

## Secondary exact sensitivity check

After seeing the data, we also checked the binary outcomes with two-sided
exact McNemar tests. Given n discordant pairs, count the smaller of wins
and losses, k. Under equal marginal probabilities, take twice the lower
binomial tail through k with probability 0.5, capped at one. Ties contribute
to the reported rates but carry no directional information for this test.
For the majority comparison use a one-sample exact binomial test on all
48 worlds. Show the same conservative factor of 16 for comparison with the
original family. These checks leave the prespecified tests above in place.

| Outcome | For / against | Exact p | p × 16 |
| --- | ---: | ---: | ---: |
| Nonfounder parent, near vs far | 47 / 0 | 1.42 × 10⁻¹⁴ | 2.27 × 10⁻¹³ |
| Mild survival, near vs far | 46 / 0 | 2.84 × 10⁻¹⁴ | 4.55 × 10⁻¹³ |
| Mild near survival vs half | 47 / 1 | 3.48 × 10⁻¹³ | 5.57 × 10⁻¹² |
| Direct survival, near vs far, recent or short, each | 8 / 0 | .0078125 | .125 |
| Peak survival, intact vs blind | 20 / 0 | .000001907 | .00003052 |
| Survival, peak vs later | 8 / 0 | .0078125 | .125 |

With only eight discordances, a percentile bootstrap can resample wins
and ties but never a loss. The direct advantages and rise over a flat
wait pass the original family criterion yet miss 0.05 in this secondary
check. Treat them as promising and in need of replication. The larger
establishment and peak history effects survive both checks.

## Replay checks

The [commands](README.md) use the code frozen at
`8dd7caf3318854ab6528446fb8a0dbe1ea0eea9b`. Both fixed index-0 demos
matched their panel rows byte for byte. This origin reached 512 agents at
57,600 then died after 58,554 ticks on the direct path and 70,903 during
the rise. It stays in the analysis. All 5,376 windows passed validation.
A separate calculation from the merged rows reproduced the means, paired
counts and bounds. SHA-256 values for the generated CSV files follow.

```text
4d7edc55d7aaa9ed7455e657e5a55bc0a446be6f9ca1d883d867242795aea1ca  full.csv
cf89074b4833a0713c7d4f78880accd3637d4dd5f9904c2925af95cc2d315bf2  effects.csv
4c8791b1de08df70c2a8d01209ec84b2cd31934aa691dfb138aeb0aebf6e8816  direct.csv
f16ca24585ee6b1cace5bc977cfc55adfc9065b8182989c1cb58ddaaaed966d7  gradual.csv
```
