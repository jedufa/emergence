# Do shared hazard plateaus improve discovery under local waste transport?

## Design and work plan

The exploratory [schedule screen](README.md) reused 12 recovery origins across 12 schedules. The winning intervention was added after interim inspection. It sustained six fresh transfers compared with three for the original schedule. Those counts motivated this independent test. A single old recovery origin checked the prospective output format.

Freeze this plan, compare.cpp, compare.py, schedule.hpp, ../flux.hpp, ../model.hpp and the shared engine and analysis code before starting the new cohort. Use 96 paired origins. For i from 0 to 95 use seed 1010000033 + 2161i and host 1020000019 + 2179i. In order, repeat (+,+), (−,+), (+,−), (−,−) for the favorable signs. Retain all starts including extinctions. Repeat identical inputs if a technical failure interrupts a run. Evaluate once at the complete sample.

Both paths use the [recovery design](../RECOVERY_PLAN.md) with divisor-four conservative waste transport before ordinary W32 clearance at every tick, no extra waste sink, gain 96, three units initially at zero weights, A at lag 2, B at lag 1, native mutation on and circuit mutation at 8 per 1,024 during evolution. The only training difference is the risk schedule. Risks below apply to unfavorable signs in units of 1/1,024.

| Ticks | Recovery A | Recovery B | Joint A | Joint B |
| --- | ---: | ---: | ---: | ---: |
| 1–3,600 | 256 | 0 | 144 | 144 |
| 3,601–6,000 | 640 | 0 | 224 | 224 |
| 6,001–9,000 | 576 | 288 | 320 | 320 |
| 9,001–10,800 | 704 | 576 | 480 | 480 |
| 10,801–12,000 | 704 | 576 | 672 | 672 |
| 12,001–14,400 | 1,024 | 1,024 | 1,024 | 1,024 |

The intervention changes timing and exposure together. For independent fair signs and indiscriminate collection, mean spoilage across the first 12,000 ticks is 32.77% under recovery and 27.10% under joint plateaus. This contrast cannot identify the separate effect of equal timing.

## Transfers and controls

For each path transplant full paired genomes into fresh scattered hosts, resetting memory and ecology. Missing donors give the standard blank recipient. Clone the same transplant for each intervention. Keep transport and both hazards at full exposure for 7,200 ticks. Both paths test new mutation off and continuing evolution with native mutation plus circuit mutation at 8 per 1,024. Sexual reproduction and recombination continue throughout.

For the joint schedule with mutation off, separately replace A or B with unrelated input, cut recurrent feedback, or change just one observed lag to A1, A3, B0 or B2. With mutation continuing, separately replace A or B with unrelated input. Leave the environmental hazards fixed. Record the first 1,800 then the remaining 5,400 ticks. Reset measurement flags between intervals, preserving organisms and ecology. Late breeders are distinct agents born in the second interval who become parents during that interval.

## Six paired tests

Use one difference per origin, preserving zeros and ties. Compute means and two-sided Bonferroni percentile intervals over 20,000 common resamples of the 96 whole origins with replacement using NumPy default_rng(1010321). Use tails 0.025/6 and 1−0.025/6. Require the adjusted lower bound strictly above zero for each positive claim.

1. Survival at 7,200 with mutation off, joint minus recovery.
2. Survival at 7,200 with mutation continuing, joint minus recovery.
3. Joint late breeders with mutation off, intact minus the better of unrelated A and B per origin.
4. Same, intact minus the best of the four timing controls per origin.
5. Same, intact minus feedback cut.
6. Joint late breeders with mutation continuing, intact minus the better of unrelated A and B per origin.

Tests 1 and 2 address distinct survival improvements, with no inference about majority success. Require 3–5 together for dependence on delayed input and feedback in frozen transfers. Test 6 addresses dependence on information when mutation continues. It cannot establish the exact timing in that regime. Treat all other observations as descriptive. A comparison crossing zero is inconclusive.

From this directory use `python3 compare.py /path/to/new.csv --jobs 2` after the plan is frozen. Add `--score-only` to validate and score the saved CSV without running simulations.
