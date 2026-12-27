# Can a gentler beginning prevent the 16 early losses?

In the [duration extension](DURATION_PLAN.md), 79 of 96 late transfers survived strict eligibility and ongoing mutation. All 80 surviving source populations reached the final transfer time, including 28 that had initially failed the ordinary test. The other 16 sources had already died by tick 14,400. We chose the longer duration and the following early schedules after seeing those outcomes. The first old development pair is a technical check only.

## Independent confirmation

Use the [ranked raw single-reading architecture](PLAN.md) unchanged. All new circuit alleles start at zero, no action instruction has been added and no prior reading is supplied. Every source starts with ordinary W32 founding reserves and eligibility 31, child credit 30 and two 15-unit payments. Both mutation systems remain on throughout. Use site blocks of length eight and the same family accounting and local waste exchange as before. Draw 96 previously unused source and host seed pairs from NumPy default_rng(150331), integer range 1,500,000,000 inclusive to 1,700,000,000 exclusive, shape (96,2). Check uniqueness before running. All schedules share these same origins.

Train each source for up to 57,600 ticks. Keep the clock and all state continuous.

| Schedule | First 4,800 | Next 52,800 | Scheduled mean |
| --- | ---: | ---: | ---: |
| Constant | 224 | 224 | 224 |
| Gentle | 128 | 224 | 216 |
| Matched | 216 | 216 | 216 |

Probabilities are in 1,024ths. Equal scheduled means need not give equal histories. The matched schedule controls the mean while differing in timing. This is a separate comparison from changing the breeding threshold or offering newborns more initial energy.

Transfer the living paired genomes to the matched fresh host at risk 384/1,024 and eligibility 60 with new mutation active. Measure intact and duplicate latest at scoring, starting with the second observed reading. Record 1,800 then 5,400 ticks and count late breeders as in [the earlier acquisition study](ACQUIRED.md). Every failed donor contributes two failed recipients with zero activity. Retain all origins and rerun only technical failures with identical inputs.

## Inference

Use [establish.cpp](establish.cpp) via `python establish.py establish.csv --jobs 3 > establish-effects.csv` in this directory. The identically named program two directories above studies a different problem. Use `--score-only` on a complete file. Compute 20,000 common origin resamples with seed 150332, using two-sided Bonferroni percentile limits at 0.025/15 and the complementary quantile for a single family of 15 contrasts.

* For each schedule compare intact survival above half, survival minus duplicate latest and late breeders minus duplicate latest. Require all three lower bounds above zero to claim a majority relying on this timing. The constant arm is the direct replication of the corresponding duration condition.
* Compare gentle minus constant and gentle minus matched separately on early survival at 14,400, source survival at 57,600 and intact host survival at 7,200. Require positive lower bounds against both references at a given endpoint for a timing advantage over both. Keep all estimates, ties and losses even if neither contrast clears the criterion.

The original 16 do not enter these comparisons. This tests whether early losses can be reduced at the population level. It cannot say which individual earlier run would have been rescued.
