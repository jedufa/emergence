# What the unattended investigation found

**28 December 2026 · W32 Duet · two fresh blocks**

The highest-ranked lead was a birth with no surviving descendants. The program found it through the draw reserved for events outside its two targeted choices. It also found a world where restoring an older reading later saved a population that died when it was restored earlier. Both results have narrow limits.

This commentary was written after the autonomous ranking was sealed. The [machine summary](summary.json) preserves all 32 cases in order. The private evidence edition includes the interactive reader, the original automatic report and raw observations.

## 1. A newborn absent from the final family tree

In founder **2297014846**, birth **174285** occurred at challenge tick **1,974**. By the endpoint, none of the 423 living agents descended through this child. No tracked memory copies passed through it to that population. This is stronger than observing zero memory copies alone. Another birth only ten ticks later had zero final memory copies yet all 423 survivors descended through it.

The trace held 2,067 early births, 1,965 below the population cap. The controller took the strongest transmitter, a zero-copy event at low population and a deterministic draw from the remaining events. The last choice produced the leading case. Its test bundle is below, next to the strongest transmitter in the same world, ranked third.

| Intervention | Draw at 1,974 | Strongest transmitter at 1,824 |
|---|---:|---:|
| Unchanged replay | 423 | 423 |
| Cancel birth and both parent transfers | 0 | 0 |
| Cancel and reserve the immediate identifier | 0 | 481 |
| Keep birth and skip one extra identifier | 443 | 0 |

Counts are living agents 14,400 ticks after the shock. Both cancellations at tick 1,974 led to extinction. Changing numbering alone preserved survival in that comparison. **Looking only at the eventual family tree would have missed a consequential event.** The intervention also changes parental energy and later interactions. Matching the next identifier leaves later allocations free to diverge. The evidence cannot isolate what the child did or prove that this birth was necessary in other settings.

The earlier birth transmitted 846 memory copies. Its apparent effect depended on numbering. The programmed follow-up gave this conflict priority over the draw. Of four alternative food sequences after the earlier event, only two unedited replays survived and one repeated the entire four-way survival pattern. **The highest-ranked birth received no additional food sequences.** There was no manual extension.

The event search logged 20,788 births across four selected survivors, found 19,491 below capacity and tested 12 during the first 3,000 challenge ticks. Ten showed no change in survival status in their original comparisons. Both changes came from this one founder. No frequency estimate follows from these selected events.

## 2. Earlier restoration could be worse

In founder **2312793509**, the software temporarily substituted the second balance reading for the third when scoring actions. It preserved the stored readings. These are separate continuations from the same world.

| Ticks until restoration | Living at restoration | Living at endpoint |
|---:|---:|---:|
| 256 | 113 | 0 |
| 320 | 87 | 488 |
| 384 | 53 | 423 |
| 448 | 24 | 0 |
| 512 | 18 | 0 |

At 256 ticks, 113 agents were alive when normal access returned. All subsequently died. At 320, a smaller population recovered to 488. The controller detected this reversal and compared 256 with 320 on eight further food fields. **Two** repeated the reversal, **five** favored earlier restoration and **one** supported both. Every intact control survived and every continuously restricted control died. The ordering changed with the environment. Delaying restoration is no general remedy.

Three of 29 selected origins had a reversed pair on their original five-point grid. Each was checked on eight more fields. Only the population above repeated its reversal. Across all 24 comparisons the longer exposure won twice, the shorter exposure won eight times, and fourteen tied. These are repeated measurements of three populations.

## 3. What the software learned and missed

The automatic detector searched 182 candidate measurements from before the shock in D. Five-fold screening selected a threshold on positive gains from food versus rest decisions, divided by all decisions in the last mild window. The engine estimates this gain using a private alternative action at the same site. The score ignores losses. It is an observer statistic, distinct from a population's total energy.

The [locked rule](LOCK.sha256) used a threshold of 41934301 / 12077875200, approximately 0.003472. On the 220 entrants in E it caught **20 of 21** survivors with two false alarms. Both earlier indicators caught 19 with one false alarm each. The new rule recovered founder 2315210602, missed 2305617295 and added a false alarm on 2308890129. The trade was one more survivor for one more false alarm. One holdout cannot establish superiority. The detector never withheld a simulation.

The software also measured where its adaptive search performed worse. On a deliberately enriched panel of 32 founders with eight alternate food fields each, 12 changed intact survival in at least one field. With equal numbers of comparisons the adaptive search identified **7 of 12** and the fixed two-field schedule identified **8 of 12**. The adaptive choices were recorded before opening the rest of the grid. Equal pair counts can consume different numbers of ticks.

## Scope and reproducibility

| Block | Starts | Lost before shock | Entered | Survived intact | Survived sustained substitution | Extra arms |
|---|---:|---:|---:|---:|---:|---:|
| D | 1,024 | 805 | 219 | 13 | 0 | 758 |
| E | 1,024 | 804 | 220 | 21 | 0 | 869 |
| Total | 2,048 | 1,609 | 439 | 34 | 0 | 1,627 |

At tick 57,600, all 439 entrants received paired challenges. Every intact survivor died under sustained substitution on its original field. The unit is a founding population. A total of 39 distinct origins received further work. The 2,505 challenge arms included 2,304 distinct requests. Repeated controls and pulses count toward work. Including development, the recorder counted **38,916,678 world ticks** and **17,011,324,124 agent decisions**. Reconstruction, retries and I/O are excluded.

The runs used Python 3.12.16 and GNU C++ 14.2.0 on Linux. The [protocol](PROTOCOL.md) set the question, founder ranges, allowed interventions and budget. Prior guided work informed those choices. No operator supplied a target or inspected fresh outcomes before both missions and the combined review were complete. Two local CPU surveys and the same pinned mission controller ran under a launch script. D's detector was locked before the E survey completed and was evaluated after it closed. This was an exploratory observer added during collection. E had already started. The investigator did not fit on E or feed this forecast back into selection.

During execution, work continued on the observer, automated ranking, reporting, checks, queue and packaging. The original controller, engine, intervention selection and budgets stayed fixed. Both missions completed without a corrective rerun. The two inboxes matched their audited versions byte for byte. The workstation ran prewritten rules without a model, GPU or remote scheduler. The result is a demonstration of bounded autonomy. Choosing the scientific problem and inventing new experimental operations remain outside it.

[Reproduce and compare](../README.md#verify-the-unattended-experiment) · [Birth policy](../hunt/PLAN.md) · [Ranking](../desk/SELECTION.md) · [Detector](../finder/PLAN.md) · [Control accounting](../crosscheck/README.md)
