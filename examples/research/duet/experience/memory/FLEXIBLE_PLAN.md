# Can an unrestricted circuit evolve its own short memory?

This follow-up to the [two-unit protocol](PLAN.md) was designed during its full run. We used the four reused origins in the two-unit screen to pick the signed dense network centered at 32. Four intact pilots transferred and none survived repeating the latest reading. In a longer replay of pilot zero the entire terminal population had a simple comparison with no loops. This observation motivates the circuit census. We also exercised the biased, ranked and paired implementations on pilot zero. None of those keys will enter this comparison.

## Matched origins

Use [open.cpp](open.cpp) via [flexible.py](flexible.py) and the [shared observer](cell.hpp). Run from this directory with `python flexible.py flexible.csv --jobs 3 > flexible-effects.csv`. Read a complete file with `--score-only`. Use all 96 fresh source and host pairs in order, seeds 1300000081 + 2333i and 1310000071 + 2341i for i from 0 to 95. Use the same keys in all models. Retry technical failures only on identical keys.

Use [the same W32 worlds, transfer procedure, late measurement window and inheritance](PLAN.md) across the eight arms. Initial circuit alleles are all zero. Each source faces risk 224/1,024 and eligibility 31 from the start for 14,400 ticks. Fresh hosts face 384/1,024 for 7,200 ticks. At 31 without new mutation, at 60 without new mutation and at 60 with both mutation sources active compare intact to duplicating the latest level. No replacements after extinction. A failed source contributes zero throughout transfer. Recombination and selection continue in every surviving host.

| Name | Model |
| --- | --- |
| dense | Two units. One ending level centered at 32. Signed input and internal weights. All four links available including both self connections. |
| raw | As dense, without centering. |
| integer | As dense, input and recurrent coefficients range from −6 to 6. |
| ordered | As dense, encode a rank at the two otherwise silent loci and permit only upward links. |
| bias | As dense, express the two otherwise silent loci as additive intercepts. |
| ranked | As ordered, without centering. Independent repeat of the first protocol's selected model. |
| pair2 | Supply both centered readings to the earlier ternary circuit with two units. |
| pair3 | Repeat the [moderate benchmark](../MODERATE_PLAN.md) with its original three units on these keys. |

The first six models have internal clipping at ±1,023 and motor readout from the sign. All have motor gain 96. The two paired references have integer magnitudes, internal ternary clipping and access to both levels from the first completed action. Their comparison measures the combined difference between designs. All but pair3 have 22 loci per chromosome, with different numbers expressed. Equal seeds match environments and initial distributions. Subsequent choices and realized mutation opportunities can diverge.

## Interventions and algebra

Repeat the live matched gain and loss checks in the intact 31 and 60 single-reading arms without new mutation. At 31 additionally give dense a link cut, reconstruction with just the most recent two readings starting from zero (recent), and four selective duplicate-latest interventions. Replace only on the identified comparison units (drop), everywhere except these units (keep), only after a nonempty gather (food) or after the remaining actions (other). These act only at scoring, preserve the actual state trajectory up to that decision and leave the first reading alone. Check that the cut arm shows zero matched preference. The recent arm tests older influence, including persistent offsets accumulated from past input.

For dense and its unbiased single-reading variants, let A be the 2×2 link matrix and c the current input coefficients. Count a comparison channel when cᵢ is nonzero, (Ac)ᵢ = −cᵢ and the entire i-th row of A² is zero. Inserting the first update into the second proves cancellation of all older state in the unclipped system. The live replay counts each identified channel and every failure of its numerical equality, since saturation could invalidate that argument. Count carriers of at least one such channel (path), carriers with no directed cycle (simple), any self connection (self), and any cycle including reciprocal edges (loop). This definition is sufficient in the unclipped system and can miss other strategies. Structure alone cannot establish that the motor output uses the signal. Bias uses no path classifier. The pair references record the earlier opposing-input classifier as path. Their other structural columns, memory probes and state activity fields are unused and recorded as zero.

## Decision rule

Apply one family of 30 comparisons, using 20,000 common origin resamples with NumPy seed 130414 and two-sided Bonferroni percentile limits at 0.025/30 and its complement. Count all 96 starts, assigning zero preference without usable gain-loss probes. Report ties, losses and every interval. A lower bound above zero supports the named direction. A negative upper bound supports a reversal.

1. For dense, raw, integer and bias separately at 31 test survival above half, late breeders over same and positive live matched direction. Require both the latter two for useful memory and all three for a majority result. Use the same tests for ranked as a replication.
2. Compare survival at 31 of dense minus raw, integer, ordered, bias, pair2 and pair3 separately. Compare ranked minus raw at 31.
3. For dense compare late breeders at 31 in intact minus cut, recent and drop separately. Compare other minus food. Exposure counts and eligibility for replacement may differ. The keep arm and structure counts are descriptive.
4. For dense at 60 test intact survival above half and late breeders over duplicated input, separately with mutation off and on. Require both for each majority claim.

Do not infer that the best observed arrangement is optimal. A benefit of the named control over its comparator can occur without a majority of populations surviving. These tests target a short computation and its consequences. There is no direct selection reward for a circuit or an action.
