# Earlier energy levels can guide gathering

**42 of 96 populations survived transfer using only the ordinary energy bin as the circuit's changing input. None survived with recurrence cut.** The centered reading contains the same information as the native policy's energy feature. The circuit also receives a constant one. The simulator never supplies the change in energy, a harvest label or a warning.

With full integer energy, 48 of 96 survived intact and 47 survived with recurrence cut. In both treatments, varying an earlier reading while holding current energy fixed changed live actions in the predicted direction on average. Only the centered treatment also showed a clear reproductive benefit from recurrence under the [precommitted criteria](PLAN.md).

The results leave a specific mechanistic question open. Repeating the current level in place of the previous one for the decision still allowed 41 centered populations to survive. The experiment establishes a role for recurrence and sensitivity to a previous reading. It does not show that computing the last energy difference caused the reproductive benefit.

## All starts and transfers

We ran all 96 fresh paired origins at commit `728b4421e5ae59ba6b35721beb673f8f53c3c656`, separately evolving the centered bin and the raw integer reading from zero circuit weights. Each training stage lasted 2,400 ticks. At the six successive risk levels of 128, 224, 288, 320, 352 and 384 per 1,024, the numbers of living sources were **96, 87, 62, 52, 44, 42** for centered and **96, 96, 94, 89, 59, 48** for raw. Every living source established an intact recipient. Extinct sources supplied standard founders with blank circuits. All those fallback populations died during transfer.

Recipients ran for 3,600 ticks without new mutation. Sexual reproduction and selection continued. Each entry below gives the number of populations still alive out of 96 or the mean count of children born during transfer that themselves bred. Means include all starts, including breeding before extinction.

| Treatment | Centered alive | Centered breeders | Raw alive | Raw breeders |
| --- | ---: | ---: | ---: | ---: |
| Intact | 42 | 10,693.1 | 48 | 11,450.1 |
| Bias only | 0 | 1,790.8 | 0 | 1,709.0 |
| Recurrence cut | 0 | 2,390.6 | 47 | 11,369.2 |
| One extra tick of delay | 4 | 4,624.2 | 30 | 12,961.1 |
| Latest level repeated for scoring | 41 | 10,489.4 | 48 | 11,391.5 |
| Independent risk each tick | 0 | 1,370.1 | 0 | 2,042.6 |

Bias only replaces the circuit's energy input with zero while retaining the constant and native policy inputs. Cutting recurrence keeps the newest reading. The repeat intervention changes only the current score calculation, leaving the actual recurrent updates and earlier history intact. Independent risk removes eight-tick hazard persistence and changes the environment in which selection occurs.

## Paired decisions

Each comparison is intact minus the indicated control across the same origins. The live response is the mean within-origin difference in gather probability for rising versus falling energy in the controlled test below. Survival and response are in percentage points. Breeders are counts per origin. The intervals use 20,000 common whole-origin bootstrap samples and Bonferroni percentile bounds across all 14 effects. Wins, ties and losses count origins.

| Reading | Effect | Mean | 95% family interval | Wins / ties / losses |
| --- | --- | ---: | ---: | ---: |
| Centered | Survival vs bias | +43.750 | [+29.167, +58.333] | 42 / 54 / 0 |
| Centered | Survival vs independent risk | +43.750 | [+29.167, +58.333] | 42 / 54 / 0 |
| Centered | Breeders vs bias | +8,902.4 | [+5,955.3, +11,896.8] | 42 / 54 / 0 |
| Centered | Breeders vs recurrence cut | +8,302.5 | [+5,579.5, +11,117.5] | 42 / 54 / 0 |
| Centered | Breeders vs repeated level | +203.7 | [−83.1, +965.0] | 20 / 54 / 22 |
| Centered | Breeders vs delay | +6,068.9 | [+3,507.1, +8,685.7] | 38 / 54 / 4 |
| Centered | Live response | +4.676 | [+2.986, +6.443] | 41 / 54 / 1 |
| Raw | Survival vs bias | +50.000 | [+35.417, +64.583] | 48 / 48 / 0 |
| Raw | Survival vs independent risk | +50.000 | [+35.417, +64.583] | 48 / 48 / 0 |
| Raw | Breeders vs bias | +9,741.1 | [+6,874.5, +12,565.8] | 48 / 48 / 0 |
| Raw | Breeders vs recurrence cut | +80.8 | [−143.0, +486.6] | 28 / 48 / 20 |
| Raw | Breeders vs repeated level | +58.6 | [−2.1, +125.3] | 32 / 48 / 16 |
| Raw | Breeders vs delay | −1,511.1 | [−3,770.7, +734.3] | 18 / 48 / 30 |
| Raw | Live response | +3.432 | [+2.314, +4.650] | 48 / 48 / 0 |

Both readings passed the joint survival and reproduction tests against bias only. Both passed the survival test against independent risk. Centered also passed the delayed-input test. Raw had fewer surviving recipients with a delay, yet more breeding children on average. Its prespecified breeding contrast remains unresolved. Neither reading passed the reproductive test against repeating the current level. Near-zero limits, especially the raw repeat comparison, are sensitive to simulation and resampling variation. The two readings were each compared with their own controls. No direct superiority test between them was planned.

## Holding current energy fixed

Before any recipient selection, we replayed two updates from empty state at each of seven current energies from 8 through 56 in steps of eight. Each founder was tested with preceding energy four units lower or four units higher. The centered founder response favored gathering after a rise in 42 origins and favored a fall in none. The corresponding raw counts were 45 and 3. Other origins tied.

For live decisions we sampled ticks congruent to 7 modulo 19. Eligible individuals had at least two completed updates of the same identity and had just survived a nonempty gather with a nonzero energy change. We held the earlier hidden state, current level and native decision state fixed. For an observed absolute change d and current energy E we compared prior energy E − d to E + d, requiring both to be positive and within the signed 16-bit range. All eligible pairs contributed, even when both alternatives encoded the same bin. Every origin had eligible pairs.

| Reading | Probe | Live actions checked | Pairs | Distinct inputs | Gather only after rise | Only after fall | Both | Neither |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Centered | Founders | — | 172,032 | 172,032 | 6,120 | 314 | 69,499 | 96,099 |
| Centered | Live intact | 4,782,760 | 304,849 | 276,820 | 25,498 | 1,885 | 235,037 | 42,429 |
| Centered | Live cut | 1,278,087 | 112,543 | 93,818 | 0 | 0 | 97,722 | 14,821 |
| Raw | Founders | — | 172,032 | 172,032 | 3,431 | 378 | 72,998 | 95,225 |
| Raw | Live intact | 5,295,923 | 296,870 | 296,870 | 16,548 | 807 | 235,127 | 44,388 |
| Raw | Live cut | 5,236,481 | 286,302 | 286,302 | 0 | 0 | 239,662 | 46,640 |

These totals describe coverage. The inferential comparison weights all 96 origins equally. All sampled actions matched the native decision replay. At the factual reading the two-step reconstruction also matched the stored state and decision. There were no paired switches in either recurrence-cut arm. Eligibility conditions the live sample on survival. The alternative histories need not both be physically attainable.

## Verification and reproduction

An independent calculation checked all 2,496 records, including origin and treatment order, extinction accounting, blank-host equivalence, probe totals and the bounds on sampled decisions. It reproduced the 14 effect means, directions and adjusted limits from the same random seed. Rescoring with the original analysis produced byte-identical effect output.

From this directory use Python with NumPy and g++ with C++20. Use a fresh output path to reproduce the panel. Add `--score-only` to analyze an existing file.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 compare.py /tmp/compare.csv --jobs 3 > /tmp/effects.csv
```

- `compare.csv` SHA-256 `a629062b8749ebfa6b4f2b081cb0aada4ba7b512a8d1e8d2e91f9c7ba593a953`
- `effects.csv` SHA-256 `ac2e4ed2e8c1ceccb334540bd10937bc61dec980e2af8be19e38a2d8b50c48b2`
