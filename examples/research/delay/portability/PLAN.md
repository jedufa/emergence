# Do the same circuits establish in fresh hosts?

This is a follow-up on previously studied donors. The original host outcomes, their probes and the donor census are available for model choice. No novel donor claim is intended. Freeze the following definitions before running any fresh recipient.

## Fixed panel

Use the 128 selected donor origins, mapping and late chromosome pairs from the delay study at tick 5,400. Use the census in living-slot order. Draw a pair together, with replacement, by recipient ID as in transfer.cpp. No donor selection. For all three missing sources transfer blank networks.

For zero-based origin i use new keys 810000011 + 2017i and 815000013 + 2039i. Cross two independently initialized W32 host seeds with two transplant draws, one keyed by each host. The two diagonal cells use the original protocol. In an off-diagonal cell only the draw key changes. A host change at fixed draw therefore retains each founder's circuit. A host seed covers placement, environment, signs, random ties and demographic randomness, including native mutations. The host effect is not purely a map effect. A draw change also redistributes the same donor's variants among IDs.

* Four ordinary recipient cells per origin. Run each for 1,800 ticks at full exposure, native mutation on and network mutation off.
* On the first diagonal cell also branch to one extra waste removal every fourth tick or separately to native mutation off. Each retains the same founders and initial state. No other change.
* First replay each original recipient from the stored census, matching both starting exact counts and all final counters. Exclude these replays from new results.

## Estimands

The primary prediction target is survival (any living agent at 1,800 ticks) from the 125 living donors. Compute a donor-level discrimination statistic for each score. Compare success against failure across **different** origins, weighting each ordered pair by its two observed rates, with half credit for equal score. Thus each origin contributes all four cells and no within-origin outcome pair. Compare to the same discrimination statistic on the single original host.

Use as scores (higher predicts survival) the correctly oriented strict separation fraction at the late donor endpoint, earned minus lost during the preceding 1,800 ticks, distinct breeding children in that same window, the original late-start lag-two probe, that probe minus the maximum absolute adjacent probe, and the sum of the midranks of strict fraction and net harvest over living origins. The combined score is the lead prediction. The original probes are available before new hosts run. No score refitting or threshold search. Report additional features as exploratory only.

Use all 128 origins for survival effects on the first diagonal cell. Use the 125 donors for estimating sensitivity to a change in host seed or transplant draw. Compute the fraction of survival flips when changing host at fixed draw, averaged over both draws, and the reverse contrast, averaged over both hosts. This is a sensitivity experiment, not a variance decomposition. Describe distributions of 0 through 4 surviving cells by original outcome. Endpoints in copied states, host cells and individual chromosomes are dependent.

For a family of five estimates use two-sided Bonferroni-adjusted 95% percentile bootstrap intervals. Resample whole origins with replacement 20,000 times using NumPy default_rng(81273). In order, use the combined score AUC, its difference from the strict fraction AUC, host minus draw flip rate, extra removal minus ordinary survival, and native mutation off minus ordinary survival. Use the living panel for the first three and draw from all 128 for the last two. The bootstrap conditions on previously chosen scores and does not correct discovery bias on the old hosts. Other estimates are descriptive, including trajectories and any observed early warning signs.
