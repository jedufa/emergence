# Circuit mutation costs populations even when survivors retain a response

At 36,000 ticks, **46 of 96** populations were still alive with both mutation streams active. With circuit mutation switched off and native mutation still active, **70 of 96** survived. Genes from all 21 populations lost between ticks 1,800 and 7,200 in the both-on arm could still establish a fresh population when sampled at tick 1,800. Pausing further mutation in place saved 12 of those 21.

This is a [planned extension](PLAN.md) of the [moderate study](../MODERATE.md) on the same 96 source–host pairs. The early neither and both results were known. Only the assay hosts used new keys. The intervention changes mutation in the recipients. All sources underwent the same training with both streams active.

## Follow the original worlds

Counts are surviving origins out of 96. Breeders are distinct children born and reproducing in the last 3,600 ticks, averaged over all 96 including zeros.

| Mutation | 1,800 | 7,200 | 14,400 | 36,000 | Last-window breeders |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neither | 78 | 76 | 73 | 69 | 4,192 |
| Native policy and traits | 81 | 79 | 74 | 70 | 4,234 |
| Circuit | 76 | 62 | 51 | 46 | 2,445 |
| Both | 78 | 57 | 49 | 46 | 2,632 |

Only 33 origins survived in all four regimes. Nineteen died in all four. Matching the original source and host matters when comparing these regimes.

The following tables give the 19 fixed comparisons. Brackets show approximate family-adjusted 95% limits from 20,000 paired origin resamples with Bonferroni percentile tails. Main effects average the on-minus-off contrasts at the two settings of the other switch. Interaction is both minus native minus circuit plus neither. The two systems have different numbers of loci, mutation operators and rates. These are effects of the configured switches. They cannot rank the damage from a single mutation.

| Outcome | Native effect | Circuit effect | Interaction |
| --- | ---: | ---: | ---: |
| Survival at 36,000 (percentage points) | +0.5 [−8.9, +9.9] | **−24.5 [−37.5, −12.5]** | −1.0 [−18.8, +15.6] |
| Ticks alive, capped at 36,000 | −84 [−2,869, +2,778] | **−7,316 [−10,952, −3,899]** | −1,189 [−6,542, +3,721] |
| Last-window breeders | +114 [−428, +651] | **−1,674 [−2,401, −982]** | +145 [−893, +1,134] |
| Alive at 7,200 and surviving fresh assay (points) | −1.0 [−10.4, +7.8] | **−18.8 [−29.2, −8.9]** | −8.3 [−26.0, +8.3] |

## Test the genomes and the existing population separately

At tick 7,200 **every available donor population** established a new population in the paired fresh host for 3,600 ticks with mutation paused. None survived with the latest energy reading duplicated in both inputs. In this panel the joint transfer effect above is entirely explained by donor availability. With both readings intact, every available origin also produced more breeding children. Absent donors contributed ties.

| Mutation before transfer | Intact minus duplicate breeders per start | Wins / ties / losses |
| --- | ---: | ---: |
| Neither | +3,278 [+2,733, +3,765] | 76 / 20 / 0 |
| Native | +3,412 [+2,886, +3,865] | 79 / 17 / 0 |
| Circuit | +2,598 [+1,994, +3,158] | 62 / 34 / 0 |
| Both | +2,365 [+1,755, +2,962] | 57 / 39 / 0 |

At tick 1,800, pausing new mutation on the original individuals preserved their entire environment, reserves, memories and age. The outcome is survival to tick 7,200 compared with allowing mutation to continue. Treat sparse survival contrasts cautiously.

| Mutation before pause | Survival change in points | Wins / ties / losses |
| --- | ---: | ---: |
| Native | −1.0 [−5.2, 0.0] | 0 / 95 / 1 |
| Circuit | +7.3 [−1.0, +17.7] | 8 / 87 / 1 |
| Both | **+12.5 [+4.2, +22.9]** | 12 / 84 / 0 |

The 21 both-on populations that later died had a median 69 individuals and five adjacent eligible opposite-type pairs at tick 1,800. The 57 that survived to 7,200 had medians of 342 and 45. The two groups had similar mean responses at sampled decisions, 0.719 and 0.721. All 78 survived a fresh 5,400-tick assay from the checkpoint, including the nine that died even with further mutation paused in place. Refounding changes the sampled genomes, population size, location, ages, energy and site history simultaneously. The [live intervention study](../rescue/PLAN.md) separates some of these changes.

## What changes inside living populations?

These are descriptive averages giving equal weight to each world alive at 36,000. Response is the difference in gather choices after a rise versus a fall in the same 40 controlled contexts. Entry scores here use **those same origins**. The all-origin entry score was 0.739. The last column requires an opposed hidden unit with a sign guarantee for every nonzero input difference and a gather-over-rest output aligned with gains. The remaining network and policy can override the unit’s contribution to the final decision.

| Mutation | Entry → final response | Positive final response | Opposed inputs | Aligned guarantee |
| --- | ---: | ---: | ---: | ---: |
| Neither | 0.741 → 0.811 | 100.0% | 100.0% | 35.7% |
| Native | 0.739 → 0.745 | 99.1% | 100.0% | 31.3% |
| Circuit | 0.707 → 0.789 | 99.5% | 97.0% | 24.7% |
| Both | 0.712 → 0.681 | 99.4% | 96.0% | 19.0% |

A positive response can weaken substantially. With both mutations active, the final-window newborn comparisons showed a weaker response after mutation in 14.4% of sampled births and a stronger one in 11.7%, averaging −0.015 per birth. The corresponding changes were 0 with neither, +0.001 with native and −0.019 with circuit mutation. Each comparison kept both parents and inherited chromosome choices fixed. They measure immediate perturbations before selection.

At entry, individuals averaged 9.40 heterozygous circuit loci out of 36 and 58.15 heterozygous policy loci out of 112. With neither mutation stream these fell to 0.31 and 10.41 in living populations. With both streams they were 10.18 and 58.88. The share reaching the highest uptake cap rose from 11.7% at entry to 28.6% with neither and 44.8% with both. Selection, recombination and extinction all affect those summaries. The data support a survival cost of ongoing circuit mutation alongside continued use of the two readings among survivors. They do not identify which mutations caused a particular extinction.

## Checks and reproducibility

See the [run instructions and counter definitions](REPRODUCE.md). At revision `23a4bd7`, all 960 earlier records matched, including both host windows, and all 288 mutation-free in-place branch checks agreed. The run reconstructed 35,256,738 sampled factual decisions and tested 790,905 newborns. A second calculation using resampling multiplicities reproduced all 19 effect estimates and interval bounds.

| Output | SHA-256 |
| --- | --- |
| `agreement.csv` | `864195b320c0355e4bc40eca03c658916d2af4eff58fd1c4a1c8eb7feec86125` |
| `windows.csv` | `9a5f95eeac7bceea568fffdc4ad84009ccd6f5a07032b72a2a5c93b250c1f3fb` |
| `assays.csv` | `1d5101e33e560326652745d1d625002b19fe0d4acf2c376e961cb7ec2b0b618b` |
| `effects.csv` | `4218627dce101eaeafa65e2e93cd715a84de33d7b8f2846ca10cf3853db18ab4` |
