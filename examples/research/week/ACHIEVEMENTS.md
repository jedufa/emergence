# A delayed warning can pay after simple strategies have already led

## What changed

Selection can favor early reproduction and still favor a different strategy over a longer interval. In the new staged environment, ordinary foraging with a simple rule gave a large early lead. Populations that evolved a working response to a past warning sometimes recovered that deficit and continued reproducing after the simple alternatives died out. This reversal held in a second prospective test. Both the opportunity to evolve before scarcity and the length of the subsequent observation mattered.

This result concerns a new W32 experiment with deliberately supplied machinery. The model supplies a memory cell, a site and time match, warnings and a veto on gathering. Four linked diploid coefficients controlling use of the warning start at zero in the evolving arm. The rule must be acquired under mutation and selection. There is no separate score for solving the warning. Nothing here shows the spontaneous origin of memory, establishes open-ended evolution or proves the cause of the historical results.

## Experiment sequence

A first feasibility screen that cleared food stocks ended with zero surviving worlds in 420 runs. Clearing accumulated resources confounded a missed opportunity with loss of the stock. We discarded that design. The revised experiment closes access probabilistically while preserving normal growth and depletion. In another small screen 162 of 560 runs survived. Both screens used only five origins and helped choose the conditions. They are excluded from inference.

The exploratory pilot used 64 origins, 16 arms and three access schedules, with identical origins across schedules. Of the 64, 57 were still alive after the ordinary prefix. Survival counts below keep all 64. The last column is the mean difference in children born in the test who themselves reproduced before it ended. A positive value favors intact memory over erasing only the readout.

| Safe access in training and test | Timing only | Supplied accurate rule | Evolving intact | Erasure | Intact minus erasure |
| --- | ---: | ---: | ---: | ---: | ---: |
| 60% throughout | 56 | 56 | 46 | 46 | −53.5 |
| 15% throughout | 0 | 48 | 0 | 0 | 0 |
| 60% then 15% | 2 | 56 | 30 | 1 | +1,826.7 |

Under immediate scarcity the task was solvable for a supplied rule, but none of the zero-start populations reached the transfer. With abundant safe access there was little cost to ignoring the warning. Switching conditions separated discovery from later use.

## First prospective test

The [96-origin protocol](PLAN.md) was committed at `f5d1ce65de0b13a85adc4673b0c7faad33353079` before using its origins. Of 96 starts, 84 reached the study. For the four matched readout arms, 64 reached the hard test. Survival at 900 test ticks was 48 intact, 2 erased, 2 inverted and 0 with unrelated new cues. The supplied rule kept 78 alive. All 960 runs count.

| Candidate minus control | Mean difference | Adjusted 99% interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| Test breeding children vs erasure | +1,908 | +1,381 to +2,436 | 56 / 32 / 8 |
| Same vs inversion | +2,170 | +1,590 to +2,760 | 58 / 32 / 6 |
| Same vs unrelated new cues | +2,123 | +1,565 to +2,654 | 60 / 32 / 4 |
| Same vs strongest simple arm in each origin | −234 | −902 to +417 | 33 / 15 / 48 |
| Terminal solver share vs unrelated training and test cues | +48.48 percentage points | +35.65 to +61.36 | 48 / 48 / 0 |

**The combined criterion failed.** Four intervals exclude zero in the intended direction. The comparison with the best of timing, ordinary, hunger and bias alone remained inconclusive. The retrospective best takes the maximum separately in each seed with the benefit of hindsight. Intact evolution averaged 2,444 test breeding children, compared with 2,221 for hunger alone and 2,679 for that maximum. Across the whole study including training, hunger averaged 15,729 against 12,834 for intact evolution.

Solver share counts an extinct world as zero. Its difference includes survival. The terminal mean share passing both the delayed warning and current food probes was 20.6% over starts. Its mean excess over the within-world product of the two shares was about 0.1 percentage points. The co-occurrence of these behaviors gives little evidence of a special association.

## Testing the individual mechanism

After seeing those results, we replayed every living individual at the onset of scarcity. All 96 transfer fingerprints matched. Each of 29,020 individuals was followed in two copies of its world until death. One copy suppressed the hidden read for that individual alone, retaining the underlying memory update. All later consequences, including changes to neighbors, were allowed. Offspring were counted by parent UID. Slot reuse ends observation of the original individual.

With the natural readout, 1,782 individuals had more direct children, 859 had fewer and 26,379 tied. Averaging within origins, then across all starts with zero for empty groups, gave +0.0277 direct children per individual (exploratory 95% interval +0.0173 to +0.0394). Among the 16,225 individuals already able to resolve both signs at every delay, the estimate was +0.0689. The 12,795 others averaged −0.0238. The 6,823 passing both probes averaged +0.0732. These subgroups are observational. Individuals sharing a world do not provide independent replicates.

## Time dependence and independent replication

An exploratory continuation reproduced every original 900-tick result including fingerprints. It held the start of scarcity and the mutation cutoff fixed. The difference in **cumulative** breeding children relative to the per-origin best simple arm was −3,315 at 900 ticks, −1,099 at 1,800, +3,473 at 3,600 and +12,480 at 7,200. At the final observation 45 of 96 intact populations survived, with none left under the four simple policies. This suggested a new question about how long an early deficit lasts.

The [second protocol](CROSSOVER.md) was committed at `1bf5526bdc46fd13a53a4438f555c83062354c63` before using 192 fresh origins. There were 1,728 trajectories, each measured three times. Of 192, 172 reached the study and 154 reached the transfer in the matched evolving arms. The table uses all 192. Breeding children are distinct study-born individuals that became parents by the observation time. Both training and test births count in the cumulative measure. Later births have less time to qualify.

| Ticks after transfer | Cumulative intact | Cumulative best simple per seed | Intact surviving | Any simple surviving | Erased surviving | Supplied rule surviving |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 900 | 14,302 | 16,890 | 109 | 48 | 5 | 161 |
| 1,800 | 17,115 | 17,246 | 107 | 8 | 1 | 156 |
| 3,600 | 22,271 | 17,279 | 99 | 0 | 0 | 153 |

| Prespecified direction | Mean advantage | Adjusted 99% interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| Simple over intact at 900, cumulative | +2,588 | +1,803 to +3,400 | 129 / 21 / 42 |
| Intact over simple at 3,600, cumulative | +4,991 | +3,119 to +6,868 | 106 / 21 / 65 |
| Intact over erasure at 3,600, test born | +10,081 | +8,398 to +11,746 | 137 / 38 / 17 |
| Intact over inversion at 3,600, test born | +9,797 | +8,004 to +11,594 | 145 / 39 / 8 |
| Intact over unrelated new cues at 3,600, test born | +10,441 | +8,721 to +12,146 | 146 / 38 / 8 |

**All five criteria passed in this second test.** Both protocols used 20,000 paired resamples of whole origins, with a separate five-comparison family for each test. Means were computed before rounding. The second test has a different endpoint and horizon from the first. Of 129 origins where the simple strategies led early, 64 changed to an intact lead and 65 still favored a simple strategy cumulatively. Another 42 already favored intact evolution and 21 tied at both times. Long-run population survival explains much of the gain. This is a fixed-horizon population result, with a separate smaller direct effect on individuals.

## Engineering delivered and next work

- Added optional W32 study hooks, a standalone CPU reference and CUDA runner, a block-level analysis, an unattended launcher, integrity checks, resumable batches and a compact summary ZIP. Historical runs retain their own source revisions.
- Compiled and linked the GTX 1660 target (sm_75). The optimized kernel matched the serial path in 50 cooperative host comparisons. Exercised failure handling, stop, restart, source and digest checks. The 46 focused tests passed. The representative CPU suite reported 398 passes, one skip, two deselections and three expected failures. A development panel of 128 worlds ran the full 13,000 ticks on the serial engine, validating both observations and the reducer away from the production seed range. No physical GPU was available here. Device execution, sustained throughput, memory occupancy and thermal behavior remain to be tested on the target.
- The [GPU study](README.md) keeps the original early snapshot after 1,500 test ticks and adds a 6,000-tick reading of the same worlds. Reserve the separate 600-million seed range. Compare 64 settings before drawing general conclusions. Screen for persistence across settings and distinguish longer survival from rare-marker spread. Treat the scan as exploration.
- For a reproducible region, use fresh origins and transfer inherited controllers into common starting populations. Vary cue reliability and lag outside training. Test loss of future reproductive success under selective disruption, with timing and current-state alternatives. Then remove the engineered site match or veto one at a time. If the advantage disappears, report which supplied component it required. Keep qualification separate until realistic device use has been demonstrated.
