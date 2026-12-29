# Does moving a pause matter over an entire life?

Secondary evaluation registered after the [placement design](../PLACEMENT.md)
and before the evaluator inspected any new cohort, family or evaluation
outcomes. The previously selected two-controller capacity examples motivated
this test. They do not enter this screen automatically.

## Freeze the sample

For each pool in 13000000–13000511 or 14000000–14000511 and each selection
arm, take the most abundant final controller passing the three-gather
placement test. Break ties by the lexicographically smallest full table.
From state zero, require voluntary GGL on the same food with the pause
between gains and then before the loss on a separate copy. Refuse every
blank. Prefer only that food after the early pause and only the other food
after the late pause. Require this for lengths one through five on one
common food. Check both food labels. Exclude every nonqualifier without
substituting easier examples. Report empty strata.

Within each cohort and selection arm, sort qualifying pools by the ascending
hexadecimal SHA-256 digest of the ASCII string
`placement-utility-v1/{arm}/{pool}`, substituting Between or After and
the decimal pool number. Break ties by pool number. Use up to eight
representatives per stratum, at most 32 controller assignments. Keep
repeat codes across pools. A paired starting pool may contribute both
arms. Such rows and the common schedules are not independent replications.

## Frozen tapes

Use 2,048 new preassigned lives of 192 signed offers **per representative
and test ecology**. Share tapes across controllers and competitors. For
life i from 0 to 2047, use separate Python Random seeds 56000000+i for
cues and gaps, 56100000+i for the hidden rule and payment, 56200000+i
for decoys and 56300000+i for permutations. Keep coins fixed between
ecologies. Start with a fair hidden sign. Before the first offer use the
common 1/32 switch chance. Thereafter use 5/128 without a pause and
zero after a pause in Between, zero without a pause and 5/32 after one
in After. Payment reverses independently with probability 1/8. Signed
cues are fair. After each offer except the last, schedule a pause with
probability 1/5, uniformly one through five blanks. No timing input is
provided to the cell.

Start in row zero at energy 64. Correct gathering gives 9, any failed
gather costs 10, and any refusal costs one. Blanks never pay. Stop at
energy zero or below, charging the full lethal cost. No reproduction,
mutation, forced actions or control over the future schedule. A surviving
life is right-censored at the final offer. Do not extrapolate its lifespan.

Compare true feedback with an independent hidden rule and payment errors
on the same gap schedule and cues, and with a random permutation of the
actual 192 potential success bits before play. Only a signed gather can
report a gain. In the interventions the state transition sees the altered
gain bit while physical income always follows the true tape. Actions are
free to diverge. The permutation preserves each tape's success count and
may retain information. The independent decoy is the main negative control.

## Measures and comparisons

Classify lives by whether at least two actual rule switches occur between
signed offers 1 and 192. Exclude initialization and misleading payments.
Use the full assigned schedule, including its part after a death. Report
all lives, fewer than two switches, and at least two separately. Count
how often each controller actually reaches the second switch. For each
of the first two changes, also score the next 12 signed opportunities
including the changed offer, clipped at the next change or horizon.
Keep scheduled opportunities following a death in the denominator.

Accuracy is correct signed gathers and refusals divided by all scheduled
signed offers. A missed offer is never correct. Use realized payment,
including errors. Report reached offers, net income per start, survival,
and paired differences in accuracy and income against both feedback
controls. Keep every start and report raw counts. Do not condition the
primary comparison on surviving to a switch.

Use fixed A or B, take all signed offers, refuse all, immediate switch
on loss, switch on two successive gathered losses, and saturating strength
counters of two, three or four levels. A loss at maximum strength resets
strength and retains preference. Any other loss switches preference
and resets strength. Include the two-level counter that also resets
strength on any blank. Try both initial preferences for each directional
rule. All competitors decline blanks. Pick the best competitor separately
for accuracy and income within each ecology and schedule group, never
per individual life. Keep every competitor's score.

Predict true feedback improves mean scheduled accuracy over independent
decoy feedback in After among After-selected representatives. Report
the arithmetic mean over selected representatives and the fraction
exceeding both decoy and strongest simple accuracy by at least ten
percentage points with positive net income advantage over both. Keep
the other origin and test combinations and all failures visible. This
is a descriptive held-out evaluation of selected examples. It does not
establish an individual's adaptation across two reversals, prevalence
in the unscreened population, or qualification.
