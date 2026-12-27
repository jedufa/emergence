# Prevent a single inherited edit before its first decision

This retrospective experiment was specified after inspecting the [native-row study](../bias/RESULTS.md) and [genealogy](../roots/record.cpp). It concerns one selected trajectory. The new hazard maps are repeats conditional on this trajectory. They are not independent evolutionary origins.

Use the engine and observer loop at `62222fdae4f0ad20f9baf8640f6605e944e1e903`. Start seed 3310814471 with an exact native row, zero memory loci and the constant feature multiplier fixed at 1 throughout. Replay 24 source windows of 2,400 ticks with risk 144/1,024. At completed tick 49,926 the child UID 155667 inherits copy 1 from UID 155643's copy 0. Check the transmitted allele at address 63, corresponding to the directed link from unit 1 to 4, and the 0 to −1 point mutation.

1. Leave the birth intact.
2. Prevent that single edit by restoring just the inherited zero and re-expressing the newborn immediately after inheritance and before its first observation. All new mutations, ordinary reproduction and selection continue.
3. For the historical challenge only, repeat with a sham restoration to zero followed by reinstallation of the −1 and re-expression before the same first observation.

Keep the clock and whole living state at 57,600. Branch into the historical hazard field and 32 fresh fields, keys `2030000051 + 2203*i` for `0 <= i < 32`. Change only the site-risk seed, following the [horizon design](../horizon/world.cpp). Raise risk to 384/1,024 for four 3,600-tick windows. Include a latest-level-only branch on the historical field for each condition. Keep all losses. Require exact agreement of the original and sham against all 32 archived gain-one rows in `bias.csv` and agreement of all arms before the intervention window.

Compare survival at 72,000, discordances, population, breeders, net intake, duration and matched decisions descriptively. A breeder is born and reproduces within one observation window. Trace the selected physical locus until structural deletion, even if its allele mutates. Track later 0 to −1 edits at this address anywhere and on tagged descent separately, and count negative expressed edges. Distinguish reappearance from persistence in a population with standing variation. No universal necessity or uniqueness inference follows from this one retrospectively selected event.
