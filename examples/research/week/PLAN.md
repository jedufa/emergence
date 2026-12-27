# When can a costly missed opportunity select for memory?

## Decision

Measure whether a population can acquire a response to a transient cue, then use it to produce offspring that reproduce in a more demanding environment. The investigator supplies a memory cell, site matching, timing and a gate on the ordinary gather action. The genetic mapping from sign to action starts at zero in the principal evolving arm. A positive result would demonstrate selection for a functional delayed response in this model. It would leave the origins of the architecture, cooperation, open-ended evolution and the interpretation of earlier archived runs open.

## Work plan

1. Preserve the existing W32 laws outside this development build. Keep the two frozen reference rows and move all study inputs, mutation and counters to dedicated fields. Compile a standalone hardware target and CPU oracle.
2. Check viability first with supplied policies. Compare current-state, timing and false-sign controls. Test a rare dominant modifier against a neutral marker. Keep changes in world survival separate from the marker's relative success in surviving populations.
3. Compare a cold start with a period of easier foraging before the hard test. Inspect the relationship between food sensing and delayed control in the same individual. Keep the all-start denominator. Measure the effect of interrupting only the readout in the final window.
4. Freeze the follow-up below before running its fresh origins. Release the launcher only after deterministic host tests, compilation and a failure/recovery exercise. Require measured device parity and autotuning at launch. Reserve separate seed ranges for the GPU.
5. For a promising result, test the strongest current-state controls, changed delay distributions, genuinely new environments and transmitted parental genomes. A negative result should guide a more specific change before a larger run. Keep qualification separate.

## Mechanism under test

* Use the study's original W32 setup with 256 scattered founders, gather below 32, protected margins, subject 1, mutation and recombination, and two 30-unit transfers per birth. The first 1,500 ticks in the CPU study use the ordinary rules. No regeneration at switch.
* Each site independently announces a fair good or bad sign. After 2–5 ticks it enters a risk window, then starts another episode. A bad gather depletes food and subtracts the actual uptake amount, a good one adds it. Access during safe ticks closes stochastically with a per-thousand probability called gap. Site stock still follows W32. An episode's favorable sign cannot be saved for later. All arms face the same schedule for a given origin. A coded gap above 1,000 means train at gap minus 1,000 and test at 850. The optional fee charges every active agent one energy unit every specified number of ticks across all arms. It is a general upkeep stressor.
* The signal is observed only at announcement. An observer must have witnessed that site's current announcement. A later announcement replaces the remembered site. Newborns get no work state. A policy can lift a veto, never force a gather or receive an answer reward. Ordinary actions, resource depletion, death and local mating remain active. Missing warnings default to waiting for the supplied cautious and evolving rules. The controller still chooses among the other six actions.
* The cell has four integer coefficients. Each sums two linked copies in [−4,4]. Store input times cue, multiply by retention each intervening tick including read time, saturating to [−8,8]. Permit gathering when readout times hidden state plus bias exceeds zero. One linked copy per parent segregates at birth. Mutate coefficients independently with probability 1/16, changing by one in either direction and clipping. The last quarter disables new modifier mutations. Ordinary mutation, selection and transmission continue. There is no frozen-agent transfer here.
* The 16 arms in order are timing alone, unrestricted, supplied good warning, supplied noise, hunger (energy at most 12), neutral rare marker, accurate rare marker, noise rare marker, zero-start evolution, read erasure, read inversion, independent input in test, independent input throughout, bias alone, scaffolded evolution and its read erasure. Scaffolded means input and retention each start at one with readout and bias zero. The rare test starts one randomly placed heterozygote per 16 living agents rounded up, with timing-only residents. All counters and ownership are reset for replacement agents without losing the completed counts for their slots.
* Measure reproduction by unique children born within the observation window who become parents before the same window closes. Late births have less follow-up. Count deaths of whole populations as biological outcomes. Also report living copy frequency, survival and the intersection of two terminal probes. The delayed probe requires both signs at each lag 2–5. The ordinary food probe requires a switch from rest to gather when current stock changes from 0 to 64. Probe conjunction alone cannot prove complementarity.

## Frozen CPU follow-up

The ongoing 64-origin pilot and earlier screens are exploratory. Preliminary pilot rows motivated this follow-up. The following ten-arm comparison uses 96 different origins, 210000011 + 1223i for i from 0 through 95. Use gap 1400, duration 2, fee 0, 1,500 ordinary ticks, then 2,700 training and 900 test ticks. Preserve all origins including extinct starts. No stopping on effect size or replacing origins. Technical failures require exact rerun. Use the complete rows in seed order, no survivor filtering. The files `replicate.py`, `reference.cpp`, `overlay.hpp` and the kernel in this commit define the executable test.

Five directional contrasts, all with intact zero-start evolution as candidate

1. Test-window breeders against zeroing the hidden value at readout only.
2. The same against negating the value at readout.
3. The same against using an independent sign at new announcements in test.
4. The same against the highest breeder count obtained within that origin by any of timing only, unrestricted, hunger or bias alone. This is a conservative retrospective envelope.
5. Terminal delayed-solver share against unrelated signs throughout training and test. Assign zero for extinction.

Resample 96 whole origins with replacement 20,000 times using NumPy default_rng(99817). Report pointwise 95% and Bonferroni-adjusted 99% two-sided percentile intervals for each mean paired difference. Require all five adjusted lower endpoints above zero for the combined decision. Report each result independently as well. This is an internal prospective test of a selected setting, without external registration. Retain the comparisons to supplied policies, exposure, food probes and survival as diagnostics.

## Independent GPU exploration

Plan a balanced 64-setting scan with independent bases across environments and all 16 arms within each base. Every full cycle contains all settings. Use a longer 2,500-tick prefix and 6,000 study ticks. Compare permissive, persistently demanding and late-demand conditions. Stop at a computing budget, never at an attractive outcome. Keep a complete block as the unit for analysis. Report incomplete coverage, realized width, throughput and any technical interruption. No CPU timing run may draw from this future panel or the previously reserved private-response replication.
