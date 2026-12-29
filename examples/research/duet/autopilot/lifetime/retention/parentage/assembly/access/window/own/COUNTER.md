# Does an alternating accumulator explain the long delay?

[One-unit study](MECHANISM.md) · [Coverage](../EXPRESS.md)

The exposed coefficients and 58 successful edits are known. The latter
increased an even-numbered reading or decreased an odd-numbered one.
They moved one rest score by 192 points at choice 202. Before inspecting
whether a closed-form description accounts for the trajectories, test
the following explanation for this one inherited controller on all six
recorded histories. All indices below start at update one.

Write E(t) for the private balance supplied after choice t. Take all
prehistory and initial states as zero. Let Δ denote a backward difference.
While the first four rows stay strictly inside their clipping range,
the first three should equal E(t), ΔE(t) and Δ²E(t). Row six duplicates
the second. The last two active memory equations should therefore be

* D(t) = ΔE(t−2) − D(t−1)
* F(t) = clip(−Δ²E(t−1) − D(t−1) − F(t−1))

For a single edit s at j, the fourth row should change by s at j+2
and by 2s times (−1)^h when h=t−j is at least three. In the absence
of clipping the fifth row should change by s times (2h−1) times
(−1)^h at every h of at least one. Its change is zero at h=0.
The inherited controller can therefore amplify an old difference
without a late event revealing the meaning of that observation.
If either fifth row clips, reflect its difference in the alternating
sign frame and accumulate the resulting boundary corrections. Check
the actual delay, hidden values, winner and all seven scores against
the direct recurrence for all single edits through the first different
choice. Report if the assumptions fail, including saturation on earlier
rows. Use the actual clipping threshold of 1,023.

For the 58 changes at choice 202 test whether the correction-free
estimate correctly predicts the terminal direction and magnitude.
Predict no sign errors among these 58, but at least one magnitude
error. Report all one-unit controls whose altered path really reaches
choice 202. Compare the uncorrected fifth-row sign flip with the
actual flip, keeping early changes distinct. Also check how the
corrections affected the long selected case and the other stale-reading
effects. An estimate at 202 conditional on earlier agreement is not a
prediction of which histories will reach that decision. No altered
physical trajectories or fitness predictions.
