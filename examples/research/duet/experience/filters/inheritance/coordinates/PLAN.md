# When the same controller breeds differently

27 December 2026. A follow-up to [the hereditary test](../RUN.md).
The original nine fields gave 9 IR successes and 8 invert successes.
The starting controllers have the same memory scores. Can ordinary
mixing alone separate their decisions? This plan precedes the new
comparisons. It reuses one origin and nine fields and has no test of
a population survival rate.

## Change of coordinates

Starting from IR, negate the sensor, incoming edge, every motor
coefficient and every outgoing active-direction edge of unit 1, on each
physical copy where present. Clipping is odd. Hidden unit 1 therefore
negates, all later contributions are unchanged and scores agree for
any history. This holds when both strands of an agent use the same
convention. It need not survive a mating between conventions.

Keep seed 4082144908, the development to 57,600, the same nine fields
(original, then 4060000011 + 10193i for i=0,…,7), and horizon 72,000.
Start every arm by applying the published IR changes once. Compare three
encodings under two mutation settings, plus one control, per field.

* **IR** retains the original convention everywhere.
* **Local** switches conventions only in the 191 joint carriers. Check
  that this gives exactly the previously tested invert alleles.
* **Global** switches conventions in every agent, including noncarriers.
* In the **fixed** setting, stop point, growth and shrinkage proposals
  only for the added memory strands and their size controls at challenge.
  Native policy mutation, mating, segregation and selection continue.
* In the **ordinary** setting, retain all mutation. The same signed
  point draw in the two conventions can now give different effects.
* For **reflected** global mutation, invert the direction of every
  memory point step at the sign-switched addresses. Use the same
  keys, sites, probabilities, bounds and growth rule. This is a
  control for how random steps are paired, with no target-aware edits.

## Checks fixed in advance

Regenerate and check the development and source. Reproduce ordinary
IR and local measurement rows. For each comparison, compare actual
chosen actions in tick and slot order with the IR arm of the same
mutation setting. Keep the first different action and identity, or
record exact equality through termination. Record strand conventions
by transmission, never by reclassifying newborns. Count mixed births.
Report all endpoints, extinctions, decisions and births.

Primary question: with added-memory mutation stopped, does any local
arm diverge from IR, and is the first different action in a descendant
with one strand from each convention? Global fixed must match fixed IR.
Global reflected must match ordinary IR. Require every action, all
measurement rows, and terminal native state and memory strands after
undoing the global sign transformation to agree in both controls.
Keep failures. Ordinary global versus ordinary IR separately tests
whether pairing equal signed steps breaks exact path equivalence.
A trajectory difference need not imply a survival difference.
