# Confirm the constant moderate regime on independent starts

The [schedule comparison](STATIONARY_PLAN.md) gave a surprising 94 intact transfers out of 96 at 384 after training at 224 only. The flat and hard conditions had almost no success. The higher eligibility extension is running and early records show that some earlier ramp donors can survive that change. Test the combination prospectively on 96 new origins. Freeze the code and plan before using them.

Use training 1200000041 + 2113i and host 1210000043 + 2143i for i from 0 to 95. Use six blocks of 2,400 ticks with unchanged risk of 224 per 1,024. The new block numbers are one through six. Retain the paired centered readings, initially blank three-unit controller, 31 eligibility, 30 newborn endowment, symmetric jungle and divisor-four exchange. Keep both mutation sources active during evolution. Retain failed starts with blank replacement founders in the fresh host as before. Repeat technical failures with unchanged keys only.

Host risk is 384 throughout. At 31 eligibility compare intact with duplicate final input, both without mutation. At 60 eligibility compare intact, duplicate final input and selective suppression of differences in units with exactly opposed input weights. Also compare intact and duplicated final levels at 60 with both mutation sources continuing. Reproduce sexually in all seven hosts.

Measure survival after 7,200 ticks and count offspring born and becoming parents in the final 5,400. Use 20,000 common origin resamples with NumPy default_rng(120781) and Bonferroni percentile limits at tails 0.025/8 and 1 − 0.025/8. Require a positive lower bound for each claim. Report negative upper bounds as reversals and all others as unresolved.

1. Intact survival above half at 31.
2. Late breeder advantage over duplicated input at 31.
3. Intact survival above half at 60.
4. Late breeder advantage over duplicated input at 60.
5. Late breeder advantage over selective suppression at 60.
6. Intact survival above half at 60 with ongoing mutation.
7. Late breeder advantage over duplication at 60 with ongoing mutation.
8. Survival at 31 minus survival at 60 with mutation disabled.

Require 1 and 2 for replication of the ordinary transfer, 3 through 5 for higher-threshold transfer with dependence on opposing coefficients and 6 and 7 for performance during continuing mutation. Compare 8 separately. There is no matched ramp arm in this replication. The higher threshold is still imposed after adaptation.
