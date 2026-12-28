# Separate parent payments from coincident controller upkeep

The [earlier payment protocol](DEBIT.md) assumed each preceding
balance was exactly 15 units higher than the new reading. That check
failed before scoring long-delay outcomes. Of the focal archive's
70,605 first differences after an edit at a parent decision, 68,552
followed drops of 15 and 2,053 followed drops of 16. The simulator
can charge a separate [one-unit upkeep fee](../../../../experience/upkeep/price.hpp)
on the same tick.

Keep both in the original census of stale readings. Use a second
factual observation to capture every actual parent payment and fee
on this archived challenge. Verify the pre-choice value, fee, rest,
pre-settlement energy, final balance and parent roles for each case.
Restrict the standalone birth-payment interpretation to those with
zero coincident upkeep. Report that comparison at each original cutoff
both with and without the selected 174174. For each of the others
the private edit hides the combined cost. No new outcome is scored
by assuming a uniform fee or dividing by a count of all deaths.
