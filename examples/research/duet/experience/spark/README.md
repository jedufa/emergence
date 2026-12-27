# How one unforced population started reproducing

**The first grandchild led nowhere.** In [the launch experiment](../launch/PLAN.md), origin 57 was the selected long survivor from random policy weights and the original reserves and layout. Its first grandchild arrived at step 59. The family represented in every survivor at step 2,400 began with a different meeting at step 286. The two parents had each started at 30 energy and earned their way above 60. They could do this before any chromosome had a two-step sensory path.

This is a retrospective reconstruction of seed 2001120458 only. All steps here count completed ticks starting at one. We chose the agents and interventions after examining that history. No additional origin or survival-rate estimate comes from this investigation.

## Which family persisted?

The native policy began with the underlying −2 through 2 draws at every locus, including the seven action intercepts. The usual strong initial action preferences were removed. There was no installed gathering rule. The original placement, traits and founder reserves remained. The [variable-width controller](../growth/PLAN.md) began as one blank unit. The experiment retains the new growth, hazard, waste and reproduction rules. This differs from a run of the unmodified historical engine.

The first birth came at step 2. Of 98 children with two founder parents, only seven ever reproduced. Agent 281 was first, at step 59. Its two children never reproduced. The population later fell as low as 23, first reaching that count at step 577.

| Child | Parents | Born | First payment | Balance before it | Lifetime children |
| ---: | --- | ---: | ---: | ---: | ---: |
| 281 | 163 and 196 | 35 | 59 | 75 | 2 |
| 318 | 231 and 232 | 58 | 286 | 341 | 14 |
| 347 | 203 and 234 | 90 | 286 | 102 | 9 |
| 362 | 318 and 347 | 286 | 296 | 84 | 14 |
| 374 | 232 and 362 | 304 | 316 | 96 | 15 |
| 376 | 362 and 374 | 316 | 328 | 90 | 13 |

**The reserves mattered.** The four ancestors started at 170, 166, 167 and 169 units in order of founder ID 203, 231, 232 and 234. At step 90, 203 and 234 paid from 101 and 106. Subtracting their initial advantage over 30 gives −39 and −33. The identical spending histories would have been impossible. In actual reruns, lowering just one of these four founders to 30 ended the world at step 597, 634, 556 or 841 respectively. Lowering all founders to 30 produced 33 births and five new breeders before extinction at step 873. Different reserves also change choices.

**The children had to earn their own fees.** Agent 318 gathered 187 times before its first mating, taking in 636 and losing 112 to spoilage. Agent 347 remained at site 265, gathered 24 times, earned 120, lost 24 and paid 24 in action costs. They both rested at neighboring sites 264 and 265 at step 286. Each paid 15 and their child 362 received 30. Nine successful gathers put 362 at 84 before its first payment ten steps later.

The engine permits close relatives to mate. Agent 362 and grandparent 232 produced 374. Then 362 and its own child 374 produced 376. Each of the 313 agents alive at step 2,400 descends from all five of 318, 347, 362, 374 and 376. This also holds for all 512 living agents and all 3,240 new breeders of the final 2,400-step window at step 7,200. There is no test here of a kin restriction.

## What controlled the decisions?

All six children in the table had width one and zero sensory depth. The first wider chromosome was born at step 11, but the first path of depth two was born only at step 2,702. In the initial family the native controller already responded to current energy, local stock, clock parity and other state. A single fixed energy threshold would miss key decisions.

The native energy feature is the clipped integer `floor(energy / 8) − 16`. For agent 318 its coefficients for rest and gather were both zero. Its coefficient for south was −1. At step 150, energy 219 gave feature value 11. Rest scored 15, south 11 and gather 12. Removing **one coefficient for that one step** raised south to 22. The action changed and the population subsequently died at step 830.

At step 286, parity added 16 to 318's rest score. Removing that term lowered rest from 55 to 39, below gathering at 49. The parents missed the birth. Among 122 births before extinction at step 822, only nine children became parents.

| One coefficient omitted for one step | Factual choice | New choice | Living at 2,400 | Outcome by 7,200 |
| --- | --- | --- | ---: | --- |
| 347 · energy on gather · 111 | Gather | Rest | 313 | 512 living |
| 318 · energy on south · 150 | Rest | South | 0 | Extinct at 830 |
| 318 · parity on rest · 286 | Rest | Gather | 0 | Extinct at 822 |
| 362 · parity on gather · 296 | Rest | Gather | 512 | 512 living |

Removing the whole corresponding feature for the same single decision gave the same four outcomes. Two changes therefore had viable alternatives, including the missed first payment by 362. A decision's consequence depends on subsequent meetings, births, exposure and which random draws different agents receive.

### Broader sensitivity checks

Each column below removes one native feature from all seven action scores for one individual's lifetime. The inherited alleles, other agents and future descendants retain their normal rules. Entries are extinction steps or survival to 7,200. The stock feature is resource minus impact minus eight times terrain, clipped to ±127.

| Agent | Energy omitted | Stock feature omitted |
| ---: | ---: | ---: |
| 203 | 1,087 | 727 |
| 231 | 541 | 810 |
| 232 | Survived | 709 |
| 234 | 499 | 738 |
| 281 | Survived | 711 |
| 318 | 934 | 695 |
| 347 | Survived | 767 |
| 362 | Survived | 1,143 |

The result for 281 is a warning. A perturbation to someone without any descendants alive at 2,400 could also end the world. The interventions show sensitivity of this realized path. They do not identify a uniquely necessary genotype or prove an advantage across populations.

## Which native policy pieces remained?

Each child receives a copy of each eight-locus policy block from each parent. We tracked the actual parental homolog selected for every block and checked all 112 inherited native policy alleles per copy against the mutation draws. At step 7,200 the 14,336 block copies among living agents trace to only four founders.

| Founder | Blocks of descent | Rest-energy locus | Gather-energy locus |
| ---: | ---: | ---: | ---: |
| 203 | 3,701 | 0 | 1,024 |
| 231 | 2,246 | 1,024 | 0 |
| 232 | 6,307 | 0 | 0 |
| 234 | 2,082 | 0 | 0 |

All rest-energy loci traced through the block from 231 and all gather-energy loci through the next block from 203. Only **208** rest-energy and **426** gather-energy copies had no intervening mutation at that locus. The rest of the block could have changed independently. Common ancestry does not establish that selection acted on those particular weights.

## Reproduce

From the repository root, using Python's standard library and C++20 g++ on a little-endian Linux CPU, choose an unused output folder.

```bash
p=examples/research/duet/experience/spark
python3 "$p/spark.py" early-family
python3 -m pytest -q "$p/test_spark.py"
```

Add `--archive launch.csv` for direct comparison to the original data. The command always checks a pinned digest of four original rows. All three 2,400-step windows and the all-low first window matched byte for byte. It reconstructs the family graph, verifies all 4,881 recorded decisions of 16 selected agents against the engine, and runs the 28 retrospective checks above. A temporary copy of the loop adds a call to check actual actions after each tick.

- `original.csv` contains the four matched windows. `family.csv` includes every individual, payments, raw energy alleles and the policy block origins. The two `hap` fields encode the selected parental chromosome for each block as a bit. The two `source` lists contain the founders in block order. The `earned` and `lost` columns accumulate realized harvests on surviving ticks before the first payment.
- `transmission.csv` counts ancestry for the first 376 IDs. Counts of living agents and breeders include the subject itself if eligible. Physical policy block counts refer to founders only. `clean` counts transmissions without mutation at the named locus.
- `choices.csv` contains the native score reconstruction and `actual.csv` the executed actions and intakes. The `bias` columns are the circuit adjustments. `gap` is each native feature's contribution to gathering over rest.
- `controls.csv` lists each separate rerun. Features 1, 14 and 15 denote energy, parity and stock. Code 16 changes starting reserves. Action −1 removes the whole feature, zero pulse means a lifetime intervention, and the birth columns cover the first window only.
