# Predict the exact private state shift in the two lives

29 December 2026 · [Case](TWO_LIVES.md)

The two confirmed effects came from replacing the reading by its
predecessor. Before inspecting the actual state histories, derive the
linear prediction from the decoded six rows. Let E be a reading,
D the fourth row and use zero prehistory. Rows one through three
store E, its first difference and its second difference. If no bounds
intervene, the fifth row also stores the second difference. Row four
obeys

    D(t) = -E(t) - 3E(t-1) + 3E(t-2) - E(t-3) - D(t-1)

For one input change s, let h count intervening updates since the
changed reading. Its effect on D is −s, −2s, +5s for h = 0, 1, 2.
From h = 3 it is 6s times (−1) raised to h. The sixth row sees the
same shift from h = 4 onwards. **Predict exact fourth-row shifts of
+90 and −18** at the two affected decisions. Verify every intermediate
state through the first different action, including the absence of
saturation at ±1,023. Check the original and substituted private scores
by two independent calculations against the earlier observations.
A bound can falsify the simple law. The other known controller had a
different recurrence and its formula must not be used here.

At the same two edit times substitute every integer reading from one
through the largest recorded positive balance in that life. Also check
both immediate neighbors even if a neighbor exceeds that range. Count
strict switches at the target, earlier differences, ties, and unchanged
choices through that target. Give the closest input change in each
direction that achieves the originally observed strict transition
without any earlier different choice. **Predict at least one of the
two lives has such a switch from a one-unit edit.** Treat this as a
sensitivity check on a selected case. Large replacements need not be
physically attainable. Do not generate any new world trajectories.
