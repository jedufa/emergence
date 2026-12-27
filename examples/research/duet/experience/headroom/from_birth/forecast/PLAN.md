# Can the response to a seven-step signal forecast survival?

Prospective CPU test, 27 December 2026. In the [24-key pilot](../RESULTS.md)
and [128-key repeat](../repeat/PLAN.md), the highest late responses
included the survivors. After inspecting those outcomes we chose a
threshold of 1.5 percentage points. In the repeat it falls between
the fourth and fifth highest scores, separating all four survivors
from all 124 failures. This is exploratory selection. The new panel
alone will test this rule. Keep the thresholds fixed even if it fails.

## Population and timing

Use **all 256** new seeds 3800000047 + 19739i for i from 0 to 255.
Check disjointness against previous keys and the concurrent food
keys 3820000039 + 17383i for i from 0 to 3. Use only the unchanged
[move driver](../world.cpp) at cap 12 and predictive lag seven.
Keep the [original conditions](../PLAN.md), including two empty
extra strands, prepared foraging policy, visible clock, supplied site
signs and personal price assessed from the first decision. Keep all
developmental failures and every challenge branch. No interim stopping
or replacement draws. Repeat technical failures on identical inputs.
Rebuild with the alternate compiler settings for indices 0, 64, 128
and 192 and require every window to match.

At 57,600, before examining challenge outcomes, compute the prediction
for each seed using only the final three mild windows of 2,400 steps.
On the original eligible decision probes, compare gathering under a
positive versus negative sign seven steps back, keeping other inputs
fixed. Include movers. Let F and A count gathers only in the positive
and only in the negative condition, and N be all eligible probes.
The score is (F − A)/N or zero when N is zero. Predict survival if
**N > 0 and 200(F − A) ≥ 3N**. For a descriptive benchmark separately
flag at least one third of living agents having a structural path of
depth seven or greater at 57,600. Require active > 0 and 3 × deep ≥ active.

## Decisions

* Primary outcome is at least one living agent on the intact branch
  at 72,000.
* Secondary outcome requires survival on that branch and on both
  private challenges replacing signs six and eight separately, plus
  extinction on the challenge replacing sign seven. Keep genuine
  memory updates. Every other combination is a negative outcome.

For each outcome, test enrichment among response-positive seeds with
a one-sided exact Fisher test conditioning on both margins. Sum the
hypergeometric probability of the observed overlap or more. Degenerate
tables give p = 1. Multiply both probabilities by two, cap at one and
require adjusted p < 0.05 and a higher observed success fraction in
the flagged group. Report the two decisions separately. Count each
seed once. No pooling with earlier panels, threshold changes or tests
on the depth benchmark. Retain all windows, case digests, predictions,
false alarms, misses and technical checks. A successful forecast in
this designed task would not identify a causal mechanism or establish
learning during an agent's lifetime.
