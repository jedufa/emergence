# Does the same population survive a different food field?

This conditional follow-up uses the completed [512-start forecast](../origin_link/FORECAST.md).
We know its outcomes, including one false alarm and one miss by the
one-third carrier flag. No additional origin enters this study. We have
not run these continuations.

Among forecast populations alive at 57,600, sort by descending **exact
fraction** of carriers of at least one of the three pre-specified
comparisons. Break ties by lower seed. Use exactly the first sixteen,
without substitutions. Preserve the one-third cutoff, including equality.

Replay each S2400 origin from zero, requiring the original opening digest
and all 36 measurement rows including both restrictions and the intact
challenge. Starting each time from the unchanged population and clock at
57,600, change only the challenge food-field key to 4060000011 + 10193 × i
for i = 0,…,7. Use these same eight fields for all sixteen populations.
Keep the original world and mutation keys, interleaving, risk 384/1024,
upkeep, eligibility, observation schedule and 14,400-step horizon.

In each new field run both the intact challenge and the original
third-reading restriction that replaces C with B at scoring. Use an
independent copy for every continuation. Retain every extinction. Check
the measurement schedule, key, demographic accounting and any unaltered
control. Report intact and restricted survival by population and by the
original cutoff, including the miss, false alarm and ranks 9 through 16.
Keep the original field separate from the eight additional fields.

These populations were selected using the forecast data. The same
population contributes repeatedly and the same fields are shared.
Describe robustness conditional on those populations and fields.
No p values, cutoff changes or new origin-level test.
