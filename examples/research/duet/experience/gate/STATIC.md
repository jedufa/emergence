# What changes immediately when eligibility changes?

Added before generating the eight-arm panel. At the end of the action
phase after deaths, sample actual ticks when (absolute tick + seed) modulo
1021 is zero in mild sources. Freeze positions, energy, sex, agent identifiers,
rest decisions and vacancies. Recompute the birth decision under both
thresholds and both choices of neighborhood on this identical state.
Use the factual population limit and original cardinal birth sites.
None of these alternative calculations advances the population. Compare
compatible edges, reciprocal pairs, unique site winners, births admitted
and the identity of leaders that would give birth. Holding the state
fixed, lowering the threshold permits at least as many eligible pairs.
It could still reduce successful births, since proposals are mutual.
When room runs out, two sets of accepted families of equal size could
have no parents in common. Include the number of common accepted pairs
and the number with the same two parents and the same birth site.
Report descriptive results for the mild phase and by half. No additional
significance test. Verify all factual allocations on sampled ticks
against the native decisions and recorded admissions. Require exact
counts and identities, including the location.

Before running any of the new panel, changed the cadence from multiples
of 1024 to the seed-offset odd stride above. The former would sample
only the even tick and always align with block boundaries. The same
seed has the same sample schedule in every arm.
