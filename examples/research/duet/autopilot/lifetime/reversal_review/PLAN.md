# Reversal v1 blind-spot audit

Freeze this draw and review rule before opening the [reversal](../reversal/PLAN.md)
outcomes. The two CPU families remain separate. Use the fixed 256 assigned
origins per family. No new origins, extensions, replacements or changes to
the main screen.

## Sampling

Use these disjoint strata separately for `level` and `order`.

| Stratum | Definition | Audit size |
| --- | --- | --- |
| `flagged` | Captured and passed the registered action screen | All |
| `unflagged` | All other captured, including empty circuits | ceil(N/10) |
| `lost` | Did not reach the sampling decision at tick 57,596 | ceil(N/10) |
| `ineligible` | Reached it, no occupant aged 7–128 | All |

Within each stratum, order origins by SHA-256 of the ASCII string
`duet-reversal-review-v1/{family}/{stratum}/{seed}` with decimal seed,
no padding or newline. Sort digest bytes ascending, break ties by smaller
seed, take the indicated prefix. This is a fixed pseudorandom draw without
replacement. Use the same rule for empty strata. Stop on missing,
inconsistent or duplicate assignments and invalid assay coverage. Keep the
original strata if review discovers a disagreement.

## Review

Re-run development from seed for each audited origin on one CPU worker.
Check the terminal tick, extinction, independent age census and winning
rank/UID, archived identity, state and frame receipts. Document shared
native code. For each audited capture independently reconstruct both
informative histories from its factual snapshot and the frozen schedule
without the primary scoring code. Check all seven actions, own feedback,
both 16-choice reversal windows, last eights and both gaps. Probe every
cue from copies of each post-gap state, including the zeroed pair.
Reapply the exact registered screen. An unflagged pass is a missed case.
Also record unflagged cases meeting both accuracy thresholds on both
reversals in the informative branch alone. This weaker diagnostic can
reveal behavior excluded by the paired criteria. It never counts as a
screen pass by itself. Retain all other action choices as misses.

## Reporting

Publish the selected seed IDs, stratum sizes N, reviewed counts n, sampling
fractions and inverse-probability weights N/n. Report verified missed cases
and the weaker diagnostic separately. Estimate totals by summing weighted
counts. Divide by the family's captured count for the sampled-unit rate
and 256 for the assignment rate. Report any classification or development
disagreements separately. Do not assign abilities to losses or absent
samples. A failed replay blocks a clean audit. With zero misses, report a
one-sided 95% upper count in the unflagged finite population by inverting
the probability of drawing none under sampling without replacement.
This treats the hash draw as random. It cannot measure sensitivity to
unmodeled learning, verify unaudited histories or establish ecological
benefit.
