# Does requiring both parents to rest stop an untrained population?

The [earlier random policies](../random_pair/RESULTS.md) often failed
before a second generation. A parent needs at least 60 energy after
metabolism, while a newborn has 30 and resting nets zero. In the
serial W32 kernel, even two opposite-sex neighbors with enough energy
cannot mate unless **both choose rest on the same step**. Gathering
can supply energy and simultaneously disqualify an agent. This motivates
a short test of the opportunity to reproduce. No outcomes for the new
origins have been seen.

## Screen

Use all 256 fresh seeds 4120000019 + 10313*i for i from 0 to 255.
Each has six histories, crossing two allocations of random founder
weights with three durations of a rule change. Keep the 256 native
founder positions and traits, energy 30, no added memory loci,
six-unit ceiling, blank insertion and mutations as in the paired study.
Draw a matrix of independent integer weights from −2 to +2 for all
seven actions symmetrically, both homologs identical. Keep the native
tie rule. Mask direct tick parity throughout. Charge each owner 1/128
per expressed unit, including blanks. Keep the interleaved eight-visit
blocks with risk 144/1024 throughout 4,800 ticks. Never screen agents
on any current or future behavior.

* Paired repeats the earlier adjacent assignment exactly. Family
  j//2 supplies the matrix in founder slot j.
* Independent keeps even slots identical, assigning odd slots fresh
  matrices at family indices 128 + j//2. It doubles distinct draws.
  This changes both local similarity and the number of draws, unlike
  the earlier rotation control.
* Use ordinary rest-only eligibility throughout (0), or allow rest
  **or gather** by each parent for the first 512 or 2,400 decisions
  of the world. Eligibility depends on the action, even for an
  unsuccessful gather. Keep all other requirements, minimum-ID choices,
  cell and capacity rules, energy and mutation laws unchanged. A
  gathering parent keeps the actual intake or loss and pays metabolism,
  any storage debit and the same 15 contribution as a resting parent.
  Every child receives 30. Restore the original rest-only rule at the
  fixed boundary. Do not prescribe actions or signal the change.
* The 512 window spans the maximum native lifespan. By 4,800 every
  agent alive at 2,400 is dead. Survival then requires new births
  after the intervention ended. Keep evolving the actual population.
  No reseeding, reset of state, selection by behavior or checkpoint
  input. Retain all deaths and zeros after extinction.

## Measurements and decisions

Count births by zero, one or two gathering parents and with any or
both nonfounder parents. Record founder death conditions. In ordinary
histories measure, before any first birth, the fraction of worlds
with an energy-ready founder, a simultaneous adjacent opposite-sex
pair with enough energy, such a pair both resting, a reciprocal
proposal and a birth. Report the analogous funnel during an opening
with action eligibility widened. Record compatible pairs where both
choose rest or gather and at least one gathers. A missed opportunity
is a descriptive observation. Causal evidence comes from rerunning
the same world under the other law.

Use one binary outcome per origin per arm for each of three endpoints.

1. Any birth by tick 512.
2. Any birth to **two** nonfounders by tick 2,400.
3. At least one survivor at 4,800, after 2,400 common rest-only ticks.

For each allocation compare each opening with its ordinary control
at each endpoint. Count the duplicate 512-tick comparison only once
per allocation, since both openings have identical histories through
that tick. This gives ten tests. Add paired-minus-independent survival
at 4,800 for each of the three durations. Use exact two-sided paired
sign tests dropping ties, Bonferroni factor 13. Require positive
direction and adjusted p below 0.05. All three endpoints must pass
for a claim of improved establishment in that contrast. An increase
in early births alone is insufficient. Report intact and failed cases.
Do not infer natural recognition or ability to survive harsh conditions.

Check that the 512 and 2,400 openings agree through the first 512
ticks and that all parents paid correctly. For a fixed subset compare
against an unmodified build at duration zero and a separately coded
eligibility change for the two openings. Keep timing and case order
independent. If a technical error arises, rerun identical inputs
after fixing it. Use a separate plan and new seeds for any long test.
