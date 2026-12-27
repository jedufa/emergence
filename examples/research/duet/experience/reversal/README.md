# The gather response changed sign, but only 11 of 80 worlds sustained both reversals

A population could evolve to gather again after a profitable harvest, then favor gathering after a loss when the environment changed, then favor gains again when it changed back. **The average signed preference followed that sequence in live decisions, inherited motor weights and fresh populations founded from the evolved genomes.** The negative response was weaker. Most individual worlds fell short of the sustained three-phase criterion.

The economic result complicates the story. In matched transfers, genomes from the same climate obtained more net energy per decision on average. They produced **fewer** breeding children on the prespecified reciprocal comparison. Every transfer in that comparison ended at the 512-individual cap. Faster replacement of dead individuals can increase breeding counts at that ceiling.

## Same number of bad harvest opportunities, different timing

We [fixed the design](PLAN.md) before running 80 new source–host pairs. The [four earlier development pairs](PILOT.md) helped choose the shared risk and were excluded. Each world started with 256 agents. Each founder and newborn began with 30 energy and needed 60 to mate. A successful pair paid 15 each. Every circuit began blank in the source and received **one raw ending-energy reading per surviving tick**. The two ranked units make a one-step comparison accessible. The native policy, including its initial gathering cutoff of 64, remained available. No agent received a climate label or a reward for reversing its response.

Each site had five spoiled ticks per 32-tick block. A clustered them. B spaced them out. Over all simulated calendars at fixed sites, spoilage followed a spoiled tick 77.99% of the time in A and 0.49% in B. It followed a good tick 4.08% and 18.43% of the time respectively. Movement and selective gathering can change the hazards experienced by agents. The schedules also differ at longer lags.

Each letter below lasts 24,000 ticks. At the end of A we forked the original world into AA and AB. At the end of AB we forked it into ABB and ABA. Each fork retained the clock, site history, individuals, genomes and working state. Both mutation systems continued. Separate one-phase controls began from the same blank source. Disconnecting all links between units left only the current level at the added input. **Both disconnected controls survived and produced breeding children in the last window in all 80 origins.** This risk allowed both policies to persist. The absence of observed failures does not guarantee future survival.

## What changed?

The live score compares gathering after a gain against gathering after an equal loss in feasible sampled decisions, holding the ending balance, earlier hidden state, current world and action randomness fixed. Positive values favor gathering after a gain. We pooled the last 4,800 ticks within each origin and averaged origins equally. The motor score is the fraction of living genotypes with an algebraic comparison channel favoring gather over rest after a gain minus the fraction favoring loss. Other actions can override that output. The fresh score averages the same decision probe across two 2,400-tick recipient climates after whole-genome transfer, cleared state and a pause in new mutation.

| Path | Live score | Sustained gain / loss / other | Motor score | Fresh score |
| --- | ---: | ---: | ---: | ---: |
| Disconnected A | 0.000 | 0 / 0 / 80 | — | — |
| Disconnected B | 0.000 | 0 / 0 / 80 | — | — |
| B from scratch | −0.011 | 0 / 5 / 75 | −0.014 | — |
| A | +0.251 | 35 / 0 / 45 | +0.375 | +0.284 |
| AA | +0.579 | 64 / 0 / 16 | +0.731 | +0.593 |
| AB | −0.053 | 0 / 22 / 58 | −0.095 | −0.042 |
| ABB | −0.139 | 0 / 33 / 47 | −0.202 | −0.105 |
| ABA | +0.362 | 51 / 0 / 29 | +0.542 | +0.369 |

All 15 planned directional tests for these three scores passed. Each required a positive A score, a negative AB score, a positive ABA score and differences in the expected direction against both branches staying in the previous climate. Brackets below are approximate 95% family-adjusted limits using 20,000 common paired resamples of the 80 origins across 30 comparisons. See [all effects and win counts](DETAILS.md).

| Score | Switch to B, AA minus AB | Return to A, ABA minus ABB | Signed AB score |
| --- | ---: | ---: | ---: |
| Live | +0.632 [+0.503, +0.757] | +0.501 [+0.363, +0.647] | −0.053 [−0.097, −0.021] |
| Motor | +0.826 [+0.673, +0.979] | +0.744 [+0.559, +0.933] | −0.095 [−0.165, −0.036] |
| Fresh | +0.636 [+0.510, +0.759] | +0.474 [+0.340, +0.621] | −0.042 [−0.079, −0.015] |

The time course matters. In the first 1,600 ticks after switching to B, the mean live score was still +0.237. It was +0.009 in the window ending at 9,600 ticks and −0.065 in the final window. After returning to A it went from −0.015 in the first window to +0.380 in the last.

A sustained response required two consecutive 1,600-tick windows, each ending alive with at least 100 matched probes and at least 0.05 preference in the required direction. **35** worlds met this at the end of A. Of these, **17** reached the loss criterion at some point in AB, taking a median of 17,600 ticks among responders. **14** still qualified at the end of AB. Of those, **11** regained and ended with the gain response in ABA, taking a median of 6,400 ticks. The full sequence rate was **13.75%** [2.5%, 26.25%]. The majority claim failed.

Only four of these 11 worlds had any final physical circuit strand whose successive diploid carriers showed gain, loss and gain polarity at all three endpoints. They accounted for 1,814 of 81,920 ABA ending copies. Across the final phase, a surviving strand passed through an average of 132 transmissions and 21 allele edits. None went through that phase without an edit. A strand traces descent, while its carrier's orientation depends on both homologs. Population turnover and mutation can create the aggregate pattern. These observations cannot establish learning by one individual.

## Better harvest and fewer breeders

A breeder is a distinct child born and reproducing in the same transfer. For the first fork, compare AA against AB in climate A and AB against AA in climate B. For the second, compare ABA against ABB in A and ABB against ABA in B. Positive differences favor genomes from the recipient's climate.

| Breeder advantage per start | First fork | Second fork |
| --- | ---: | ---: |
| Climate A | −56.1 [−80.7, −30.8] | −45.6 [−73.5, −21.0] |
| Climate B | −19.9 [−46.6, +4.0] | −9.6 [−29.4, +8.2] |
| Mean | **−38.0 [−53.8, −22.4]** | **−27.6 [−47.6, −10.8]** |
| Mean minus the corresponding mean with the latest reading duplicated | −37.5 [−55.1, −21.5] | −22.8 [−42.8, −4.6] |

Neither fork showed the required reciprocal breeder advantage. The descriptive net harvest comparison went in the other direction. Net harvest subtracts spoiled intake from good intake and divides by decisions. It excludes other energy costs. These differences are exploratory and do not replace the planned outcome.

| Recipient and home donor | Advantage per decision | Positive origins | Advantage with current level duplicated |
| --- | ---: | ---: | ---: |
| A, AA | +0.106 | 75/80 | −0.010 |
| B, AB | +0.068 | 70/80 | +0.010 |
| A, ABA | +0.086 | 69/80 | −0.004 |
| B, ABB | +0.041 | 64/80 | +0.008 |

All 1,280 second- and third-phase transfer branches finished full. For AA genomes in A, intact history versus duplication reduced the share of spoiled gather attempts from 16.8% to 10.4%. Net harvest per decision rose from 0.639 to 0.750. Mean occupancy rose from 504.2 to 506.4. The intact branch recorded 90.3 fewer births, exactly 90.3 fewer deaths and 53.8 fewer breeders. At fixed initial and final population, every extra birth corresponds to an extra death. The data do not establish which genotype would spread in direct competition. A useful next test would compare rare, neutrally marked variants in the same world and vary empty capacity independently of food timing.

## Verification

The [reproduction guide](REPRODUCE.md) covers the isolated build and evidence checks. The experiment at `0b88ad20916d0863b01e37b5f02da43a9684ef94` checked 442,193,007 sampled actions. Of 91,989,652 matched probes, 19,247,423 involved an algebraic difference channel and none showed a clipping discrepancy there. An independent reader verified all 30 effects and interval limits and reconstructed endpoint orientation from 203,158 diploid records. Re-reading the raw files reproduced all six frozen output tables byte for byte. Eight focused tests passed.

| Output | SHA-256 |
| --- | --- |
| `windows.csv` | `9ddf01bb957172470743e3cb0d2fc40ce7b2ed9529784c65ac7061d85860a516` |
| `chromosomes.csv` | `293b35b9a5569e3716878ebea23ad80b5e28d65ba6622d60c8f2c5ffbf9ed234` |
| `effects.csv` | `8cdfa20c7cab0b1dc72b74a8d6f5f4ee2e7f2738fa6f4433d1a9b1785fafb9de` |
