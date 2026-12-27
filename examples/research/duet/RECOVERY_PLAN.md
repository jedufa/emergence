# Can local transport replace the extra removal of waste?

## Motivation and work plan

The first dual forecast study allowed each site to remove one extra unit of existing waste per tick. Unassisted transplants gave 0/96 surviving recipients. In an exploratory replay on the first 16, moving waste to adjacent sites without deleting it restored 14/16 under the fastest exchange. All 14 had donors trained with extra clearance. The test did not address discovery from scratch. Two of these earlier origins also rehearsed the new output format.

Freeze this plan, recovery.cpp, flux.hpp, model.hpp and recovery.py before starting 96 independent origins. Use 980000017 + 2111i as the source seed and 990000019 + 2179i as the host for i from 0 to 95. Cycle through the four sign conventions as in [the main panel](PLAN.md). Count every origin, including extinct sources. Repeat identical inputs if a technical failure interrupts a run.

## Intervention

Use the original A2/B1 five stages, 14,400 ticks, 36 zero-start coefficients, gain 96 and mutation rate 8 per 1,024 during evolution. Retain the native forager, balanced transfers, reproduction threshold 30, selection and native mutation. Copy no controller from the earlier work. Compare these three world rules throughout training and in a crossed design at transplantation.

- Ordinary W32 decay removes one unit per nonempty site.
- The previous intervention removes one additional unit before ordinary decay if possible.
- Transport shifts existing waste before ordinary decay. Each edge sends the integer part of the absolute difference divided by four from the higher to the lower neighbor. Compute all transfers from the same field on the torus. Each site has four neighbors. Check bounds and exact conservation at every step. This change lets more sites contribute to ordinary decay. It can change both growth and local perception. It adds no food and supplies no behavior.

## Transfer

Transplant whole paired genomes to fresh scattered founders as in PLAN.md. If the source died, use the standard baseline recipient with zero circuit weights. Expose both hazards fully for 7,200 ticks. Use no new mutation during the nine crossed transfers. Separately test the transport-trained donors with both mutation processes on at the original rate, and again with the circuit rate reduced to 1 per 1,024. Include a slower transport (divisor eight) with no mutation.

Use the transport-to-transport transfer with no new mutation for the behavioral controls. Substitute unrelated A, unrelated B, cut recurrent connections, or move A to lag 1 or 3 or B to lag 0 or 2. Intervene on the input only. Record the first 1,800 ticks and the remaining 5,400 ticks separately. At the boundary, reset measurement flags for individual reproduction. Count a late breeder only if both its birth and its first successful reproduction occur in the second interval. Lifecycle and environmental state carry across.

## Nine paired tests

For each effect compute a whole-origin difference. Use NumPy default_rng(98321), 20,000 common resamples and two-sided Bonferroni percentile limits at tails 0.025/9 and 1−0.025/9. Require a strictly positive adjusted lower bound for each named result. A failure to clear zero leaves the direction unresolved unless the entire interval lies below zero.

1. A majority of starts succeed under transport in training and transfer. Compare survival at 7,200 against 0.5.
2. Survival advantage over ordinary rules throughout.
3. Training effect compared with ordinary training, transport in the recipient for both.
4. Recipient effect compared with ordinary clearance in the recipient, transport training for both.
5. More late breeders than the better of unrelated A and B per origin.
6. More late breeders than the best of four mistimings per origin.
7. More late breeders than under feedback removal.
8. A majority of starts survive when both kinds of new mutation continue at the training rate in the recipient.
9. More survival under reduced circuit mutation than under the training rate with native mutation on in both.

Separate claims. Require 2 through 4 together for an advantage at both stages and 5 through 7 for dependence on delayed input. Test 1 measures reliability. Test 8 measures reliability under continuing change. Tests 1 through 7 use no new mutation in the recipients. All other comparisons are descriptive. No parity or equivalence claim with extra clearance follows from similar counts. This experiment changes the local physics and does not retrospectively diagnose earlier archives.
