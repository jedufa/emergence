# Does temporal clustering itself change the value of confidence?

29 December 2026 · [Observed schedule design](../noisy/PLAN.md) ·
[Frozen rules](../confidence/selected.json)

This is a post hoc question prompted by the native comparison.
The sample gave K2 a net margin of +56 over K1 with independent
flips and −1,291 with paired flips. Those masks differed in their
positions and realized rates. Keep the eight observed cue orders,
both starting targets, the four historical bodies and 60 scheduled
offers. Use only K1 and K2. Do not select any new rules.

Compute four exact counterfactual expectations for each pairing.

* Draw an independent flip at each offer with probability 1/8.
* Draw once per consecutive disjoint pair with probability 1/8.
* Uniformly choose exactly eight individual positions out of sixty.
* Uniformly choose exactly four entire pairs out of thirty.

The last two have eight errors every time, including unexposed
offers. Count the energy change up through death with no revival,
using the observed common physical charges, the archived initial
balances and the same life limits as in the [public ledger](../noisy/ledger.py).
Check all exposures and the timing of the pair boundary. Sum exact
integer path weights before converting to expected returns. Include
latent and realized action accuracy, gather counts, net energy,
survival and any misses. Distinguish the two positions of each pair.

A surviving K1 gather on an odd-numbered offer must give the correct
realized response on the following offer under paired noise. Both
then have the same currently paying sign. Test this directly.
Expect K2 minus K1 to be lower for paired noise than for individual
noise in both comparisons. Leave the direction under individual
noise open after seeing the small observed advantage. Do not treat
variation of mask placements as new independent origins or new
native observations.
