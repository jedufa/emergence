# Does the comparison need time to spread?

At tick 14,400 in [the ranked two-unit study](ACQUIRED.md) all 80 surviving source populations contained the exact comparison. In the 28 failed transfers the median carrier fraction in the source was under 5%. More time could help through increased frequency, or it might expose fragility and losses. This is a follow-up to that observation. No new origins enter the estimates.

Run [duration.py](duration.py) with [continue.cpp](continue.cpp) from this directory. Use `python duration.py duration.csv --acquire acquire.csv --jobs 3 > duration-effects.csv`. The previous file must have SHA-256 `9dace6be00901edb31f39fa96529e26725f3489fe2caac345f33885b1d292235`. Validate its shape and all 672 initial and source records against the new execution before scoring. The development check uses the first of the four old pilot pairs only.

Continue all original 96 sources with the original 224 risk, block duration eight, eligibility 31, net family payments, mutation and unbroken world clocks to tick 57,600 or extinction. No host feeds anything back to the source. At 28,800 and 57,600 repeat the original transfers with the same fresh host keys and unchanged 7,200-tick challenge. Use intact and duplicate latest at eligibility 31, at 60 and at 60 with new mutation active. Track matched comparisons in the first two intact conditions. Retain all starts. Zero activity after extinction. Retry only identical keys on technical failure.

Use 20,000 common origin resamples with seed 128992, two-sided Bonferroni percentile limits at 0.025/20 and the complementary quantile for the following 20 comparisons.

* At each later time compare the source fraction carrying the structural calculation to tick 14,400, assigning zero if extinct.
* At each later time and each of the three challenges test intact survival minus survival after 14,400 training ticks, survival above half and late breeders over repeating the latest reading.

A positive lower bound supports the named direction. Require the first survival contrast for an improvement, both latter tests to claim a majority with evidence of a benefit from timing. Report wins, ties, losses and the descriptive number of old failures recovered and old successes lost at each time. The timing comparison is across elapsed source times in the same histories. It cannot attribute a benefit solely to the prevalence of a given circuit or guarantee long-term persistence.
