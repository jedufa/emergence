# Do new populations independently evolve this calculation?

A prospective repeat of the [independent founder history](../opening/LONG_PLAN.md).
The first series had four survivors in 256 S2400 histories. The detailed
replay showed a useful comparison at addresses 0,1,2. We have seen
the first survivor's inheritance and interventions and know all four
winners. The retrospective census and other field tests are underway.
We have **not** opened the comparative wiring results. We will not
use any of that series in the tests below.

## Design

Run S2400 alone on 256 new world keys 4270000017 + 7907 × i,
i = 0,…,255. Identical policies at initialization means the same
randomization law, with an independent matrix for each of the 256
founders within a population. Start empty. No transplanted weights,
memory genes or supplied fitness. Seed controls everything, including
the new hazard field. Use the same fixed windows, costs, rules,
connections, mutation rates, ceiling, direct clock mask, observation
schedule and two restriction branches. Keep both active and extinct
worlds. No substitutions, early stopping, pooling or parameter search.
This validates the chosen law, with no new comparison to other
payment or mating rules.

Save the state at 57,600 and 72,000. Reconstruct the hidden state
and run the unchanged [census](RECURRENCE.md). Keep the original
0,1,2 addresses, and separately the union over isolated increasing
triples, including both orientations when the motor contrast is
correct. Measure before the high-risk step. Record carrier counts and
all triple patterns. Require the active census, width and reach to
agree. On seed indices 0,32,…,224 repeat with the unmodified
full-panel driver and require identical measurement rows.

## Tests

One origin is one trial. Use four tests with Bonferroni factor four.

1. Among entrants to the challenge, is any aligned **0,1,2** carrier
   at 57,600 positively associated with intact survival at 72,000?
2. Same question with **any** permitted triple.

Use upper-tail Fisher exact tests conditional on the number of hits
and the number of successes within entrants. Use p = 1 for an empty
or invariant comparison. For each also report the contingency table,
including missed survivors. These presence flags were chosen in
advance, even though a single rare carrier may tell us little.

3. Across all starts, is intact survival different from the paired
   two-reading restriction?
4. Same question replacing just the third reading.

Use two-sided exact sign tests dropping ties and require more intact
winners for a claim of benefit. Significance threshold 0.05 after
correction. Keep all four results even if very few populations survive.
Report the old 25% response flag descriptively. A test of prospective
association is distinct from a demonstration that the computation
caused survival. Conditional challenge branches can measure the effect
of older readings in these histories. No test establishes general
intelligence, self-designed sensors, social behavior or unlimited
memory.
