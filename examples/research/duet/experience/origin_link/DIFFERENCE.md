# Did evolution build a difference detector?

This explanatory follow-up uses the selected case, not a population
sample. We identified 0 → 1 → 2 as the most frequent three-reading path
at 57,600, in 278 of 512 agents and later 506 of 508. The predominant
tagged input has negative sign. The two successive links have opposite
signs. In the original field removing either one killed the population.
Keeping only those two connections also killed it. The original-field
removal of **0 → 2** killed the population as well. Limiting the scores
to three readings left 488 alive. At this point we have not inspected
the joint signs of the complete triangle or the other food fields.

## Exact property

Number units from zero. At decision t let A,B,C be the three preceding
end-of-tick energy readings, newest first. An intact triangular circuit
can bring C and B to the same unit by two paths of different lengths.
The candidate detector must have these expressed weights.

* Unit 0 has sensory sign s = ±1. Units 1 and 2 have no direct input.
* Each of the links 0 → 1, 1 → 2 and 0 → 2 is nonzero.
* The direct link's sign is the negative of the product of the other
  two. Let q be s times that product.

In this case unit 2 equals **q × (C − B)** for all three readings
between 0 and 1,023. Each intermediate magnitude fits without clipping.
For larger balances replace C and B by values clipped at 1,023, since
unit 0 clips on entry. Count the structural matches and check the
identity against the observed hidden state in every carrier at the two
endpoints, including short lives with zero padding. Separately count
carriers with q times (rest output minus gather output) positive. In
these agents a previous gain from C to B favors gathering and a previous
loss favors rest in this unit's contribution. Other units and the
native policy can still override it. Check all 1,024 squared possible
pairs B,C for each qualifying sign pattern using a direct circuit
evaluation and the analytic expression.

For a matched challenge repeat the 25 fields of the [planned study](PLAN.md).
In separate copies keep the three triangular connections and remove
every other inter-unit connection, or remove **only** 0 → 2 from the
intact circuit. Leave all direct sensor and output weights in place.
Compare intact, two edges, triangle and missing direct edge on every
field. Require population, energy and recorded totals from both
implementations of the original direct-edge removal to match.

Also inspect the transmission chain behind the tags for the input to
unit 0 (UID 63306, side 0), rest motor of unit 2 (98476, side 1),
link 1 → 2 (101180, side 0) and link 0 → 1 (116174, side 0).
The evidence already shows that all four tags occur along one line.
Identify when the direct 0 → 2 first became nonzero on that line,
if it did. Describe where the comparison arose on the transmitted
strand in isolation and where the second strand contributed. Do
not claim these are the first carriers in world history.

This is an explanatory analysis after seeing ablations on one chosen
world. It can identify an evolved computation or falsify the proposed
form. It cannot establish generality across independently evolved
populations. All outcomes, including partial matches and failures,
will be retained.
