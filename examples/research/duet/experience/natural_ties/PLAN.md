# Does an older reading settle decisions in other populations?

The [earlier result](../filters/inheritance/outputs/older/ties/README.md)
was on one selected history with its third reading already replaced
during scoring. We know the outcomes and some circuit frequencies in
two panels of 1,024 random starts. None of the following continuations
or action probes has been run. This test concerns **conditional use**
in previously successful populations. It cannot estimate a discovery
rate among unselected starts.

## Populations and assignment

Take every ordinary survivor at step 72,000 from
[no_new](../origin_link/no_new/data/origins.csv) and
[independent](../origin_link/independent/data/origins.csv) except
3869184017, which shares the earlier selected origin. That gives 19
independent origins. Replay ordinary S2400 from tick zero, including
mutation and unrestricted scoring. Check both the 57,600 and 72,000
state hashes and all 28 reporting windows against their original records.

Index the origins in ascending seed order with i starting at zero.
Assign food fields 3905000021 + 7919 × (4i + j) with j = 0 for
measurement, j = 1, 2, 3 for prospective tests. Check for key reuse.
All start from a private copy of the exact 72,000 population. Keep high
risk, individual bills, the original clock and normal inheritance.
Stop mutation at 72,000 to isolate inherited variation. Change the
food key only. Keep actual memory updates throughout.

## Measurement and predictions

Use only the first field for 3,600 steps or to extinction. Letters
A through E denote genuine energy balances from newest to fifth
newest. For every fifth absolute tick with remainder two, calculate
the real decision and the two private replacements below. Use the same
agent, updated site, wealth, age, action key and opportunities for each
calculation. Check that the factual choice equals the action taken.

* D→E supplies E in place of D, with width ≥4 and age ≥5.
* C→B supplies B in place of C, with width ≥3 and age ≥3.
  This companion test addresses the younger reading already implicated
  in survival in the two earlier panels.

For each replacement and origin, split eligible probes by A=B and
A≠B. Record differences in input values, score vectors and chosen
actions, including transitions between gathering and resting.
The primary diagnostic is changed actions divided by eligible probes
in each group. Also compare rates among unequal replacement values.
As a stricter descriptive check, in each origin and replacement,
pair the first eligible A=B probe with the first eligible A≠B probe
in each stratum with identical age, current energy, site and potential
signed harvest at that site. Retain the number of matched strata,
ties and discordances. This controls some context differences, leaving
other differences such as policy, neighboring agents and time.

Flag a replacement when both groups have at least 1,000 eligible probes
and the tied rate is at least 1% and at least twice the unequal rate.
On each new field predict survival with genuine histories and with
replacement only on unequal decisions. Predict extinction under both
unconditional and tied-only replacement if flagged, survival in both
otherwise. Commit the predictions before launching any test fields.
These thresholds are specified here without calibrating on these probes.
Keep false alarms, misses, unflagged origins and any failed baselines.

## Paired futures

Run all three fresh fields through step 86,400 or extinction. For each
field use a common unmodified control and three arms per replacement.
Apply the substitution on every eligible decision, on ties only or on
non-ties only. Re-evaluate the gate from the true history at every
decision including those of descendants. Verify parental copies on every
birth and zero mutation. Retain all seven outcomes even if the diagnostic
was silent. A positive outcome is at least one living agent at 86,400.

For each replacement compare (1) baseline with ties-only and
(2) non-ties-only with ties-only. Each origin contributes one paired
difference in **number of surviving fields**. Drop zeros for two-sided
exact sign tests, p = 1 for no discordances. Multiply each p by four
and cap at one. A positive population-level conditional survival result
for either replacement requires both its adjusted p values below 0.05
and positive directions. Assess this over all 19 origins, without filtering
on the forecasts. Score predictions separately and report every exception.
For a descriptive stricter recurrence count, require the four-way
pattern of living baseline and non-ties-only with dead unconditional
and ties-only on at least two of three fields of the same origin.

Frequencies of tied and unequal opportunities may differ. Neither
gate randomizes equality or guarantees equal exposure to changed
choices. Distinguish an observed asymmetric dependence from an explicit
switch mechanism. Fields and individual choices are not independent
origins. Repeat the first origin of each source panel with alternate
compilation, mating and history reconstruction, matching observations
and state hashes. No production or GPU changes.
