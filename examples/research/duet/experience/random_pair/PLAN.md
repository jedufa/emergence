# Can a population start without a supplied action, schedule or forager?

## Development before the new origins

Earlier [clock pairs](../sparse/PLAN.md) already knew how to alternate.
Here we mask that input throughout. Starting from the first decision every
agent pays the [personal cost](../upkeep/PLAN.md) of 1/128 per expressed
unit each tick, including blank units. Founders start with no added memory
genes. The experiment supplies the native sensors, a balance input,
ordered growth, a deliberate distribution of neighbors and a hazard
which rewards a two-tick comparison. No memory state passes to a newborn.

The short pilot in pilot.cpp reused 32 keys 1050000013 + 2111*i, i from
0 to 31. It stopped at 2,400. The near and separated arms kept 9 and 0
worlds with a randomly chosen single sensor and two actions, 10 and 1
with random weights between two actions, and 4 and 0 with independent
weights across all actions. Select the last, least constrained policy
even though fewer survived. Do not mix any pilot outcome into the study.

## New paired starts

Take 512 seeds `4010000009 + 11939*i`, i from 0 to 511. No outcome-based
retries, changes of setting or extensions to this list. Each starts the
same W32 native arrangement and body traits, with energy 30. A child
starts at 30, parents need 60 and pay 15 each. No +100 overrides.
For each of 128 policy draws make a complete native matrix of action
weights from −2 to +2 using separately addressed 32-bit draws modulo
five. All seven actions have identical initialization laws. Both copies
of a founder receive the same matrix. Set the tick parity input's
coefficients to zero. At each subsequent birth, suppress its expression
but leave mutation fully active. Other cues including identifier parity,
age and local environmental traces remain. All action channels compete.

* **Near** gives each consecutive pair of slots the same policy.
* **Split** rotates the odd slots' draw indices by 64 families. Preserve
  all founder positions, native traits and the same multiset of policies
  in both even and odd slots. Check equal policies across arrangements.
  Count how many designated pairs were neighbors in each arm.

Use the same [alternating energy](../growth/PLAN.md) environment, zero
initial width, six-unit ceiling, blank insertion and native and circuit
mutations throughout. No shared payment. Run both arms to 57,600 at
144/1024 then increase to 384 for 14,400 ticks. Check access to just the
last two balances from the risk increase on a private copy (short).
Within near, also delay the rise by 14,400 ticks. Compare six intervals
of length 2,400 at 144 throughout with six at 176, 208, 240, 272, 304
and 336. Then keep both at 384 for the final 14,400. Restrict a copy of
the gradual arm to the two most recent balances only at peak (blind).
Repeat the older reading to fill missing history at scoring. Do not
double-count copies of extinct sources. Every founder path is represented
in every scheduled window, with empty rows on extinction.

## Tests

Use two-sided paired sign tests with exact binomial tails, discarding
ties. Apply a factor of eight across these eight tests. Require positive
direction and adjusted p below 0.05. Each seed is one unit.

1. Near minus split for a birth to any nonfounder by 2,400.
2. Near minus split for a birth to two nonfounders by 2,400.
3. Near minus split survival at 2,400.
4. Near minus split survival at 57,600.
5. Near minus split survival at 72,000.
6. Near direct minus short survival at 72,000.
7. Near gradual minus delayed-flat survival at 86,400.
8. Near gradual minus blind survival at 86,400.

Use 1–4 together for a claim that starting placement improved
establishment. Evaluate resistance to the risk change separately.
Report survival rates over **all** starts even if just one succeeds.
Retain denominators, complete windows, actual fees and close-kin births.
If a demonstration is possible take the first direct near survivor in
seed order, otherwise first gradual survivor, never the longest or the
largest. Check the same path again in isolation without branch outcomes.
If both paths fail, report failure. This design does not reproduce the
historical GPU platform, or start with uncorrelated founders in space.
