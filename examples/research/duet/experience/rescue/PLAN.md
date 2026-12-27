# Can existing populations recover without a new generation of founders?

In the [mutation study](../erosion/PLAN.md), some populations that died in place still supplied genomes capable of surviving in a fresh host. This follow-up was designed after interim results. Transplant changes population size, reserves, locations, site history and genomes simultaneously. Test narrower interventions on the original living individuals. This is a mechanistic diagnosis on previously studied origins.

## Matched interventions

Use [rescue.cpp](rescue.cpp), [place.hpp](place.hpp) and [rescue.py](rescue.py). Reproduce the 96 original moderate sources and their hard hosts with both mutation streams active through tick 1,800. Match all six training records and the pre-intervention host record. From that checkpoint, keep the same clock, hazard schedule, surviving individuals, age, health, sex, genomes, recurrent state and eligibility at 60. Freeze new mutation. Draw a placement key 1360000041 + 2203i per origin for i from 0 to 95. Use separate counter domains for the order of individuals, site samples, translation, tile order and orientation. These keys affect only the interventions. Do not select or replace extinct starts.

1. **Unchanged.** Match the earlier 5,400-tick in-place mutation pause on all 13 recorded demographic and harvest counts.
2. **Translate.** Shift every agent by the same nonzero random toroidal displacement. Preserve all neighbor relationships while changing local site history. Keep fields fixed in place.
3. **Scatter.** Use a random permutation of sites without replacement. Keep agents and their energy unchanged.
4. **Tiles.** Randomize the order of 256 disjoint 2 × 2 tiles. Use two adjacent sites in each, with one site in the final tile if needed. Use a random global orientation and translation. Leave the other half of every tile empty. Assign the same shuffled list of agents as in scatter. This increases local contact opportunities while preserving total population and overall density.
5. **Paired.** Use the exact same occupied sites as tiles. Split the shuffled list only by expressed mating type, alternating types until one runs out. Randomize which end of each pair gets its first member using the same site order as tiles. No sorting by energy, age or genotype. Compatible neighbors still have to accumulate energy, rest, agree on a partner and find a birth site.
6. **Clear.** Remove accumulated waste, ecological impact and pending impact from every site, leaving food and other fields unchanged. No food or energy is added at the intervention.
7. **Sites.** Restore all mutable site fields to the original host's initial state. Shift nonzero scheduled disturbance deadlines by 1,800 so their delays are preserved. Hold terrain and the absolute clock fixed. This changes food and other local hazards together.
8. **Redistribute.** Divide current total energy equally among all living individuals, assigning integer remainders by shuffled order. Preserve total energy exactly.
9. **Supplement.** Add 30 energy per living individual, one newborn endowment. This is the only intervention adding energy directly to agents.
10. **Paired and clear.** Combine the exact paired assignment with damage clearance.

Measure the immediate contact graph, including undirected opposite-type edges with both endpoints eligible. Reproduce the next 128 ticks on an isolated copy for early births and harvest. Separately run 5,400 ticks uninterrupted from the intervention to host tick 7,200. The short observation is contained in the long one. Breeding children are distinct individuals born and reproducing in the long window.

## Contrasts

One family covers the following ten differences on each of two outcomes, 5,400-tick breeding children and terminal survival. Subtract the second condition from the first.

* Translate versus unchanged, scatter versus translate, tiles versus scatter, and paired versus tiles.
* Clear versus unchanged and sites versus clear.
* Redistribute versus unchanged and supplement versus unchanged.
* Paired and clear versus paired, and paired and clear versus clear.

Use the existing paired bootstrap with 20,000 common resamples of the 96 origins, NumPy seed 1362551, two-sided percentile tails 0.025/20 and 1 − 0.025/20. Report wins, ties and losses. Use a positive lower bound for evidence of improvement and a negative upper bound for impairment. Leave other directions unresolved. Sparse binary differences can give misleading intervals. Include all zero outcomes for starts already extinct. Fix the interventions before running them on the 96 origins. Repeat technical failures on identical inputs only. The four development origins with cyclic pilot placement keys are excluded.

The immediate contact and 128-tick counts are diagnostic. Report recoveries and losses against the unchanged branch together. A local increase in contacts need not improve long-term survival. Translation changes site exposures while preserving adjacency. Tiles versus scatter changes spacing and the arrangement of empty sites. Only paired versus tiles preserves the exact occupied sites while changing who neighbors whom. None of these contrasts identifies a unique cause of every extinction.
