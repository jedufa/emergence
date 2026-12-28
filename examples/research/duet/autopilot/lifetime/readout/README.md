# Fixed normalized-magnitude readout probe

On the frozen late 256-origin census, a single offline
[alternative readout](PLAN.md) exposed some persistent values in the
motor scores without changing decisions. At gap 64, two sampled
individuals' score vectors differed with constant/alternating inputs;
one differed with bounded variation. Sign-only scores differed in
zero. Neither readout changed any winning action in any of these
paired comparisons at gap 64 (or any of the other sampled gaps).
The alternative used the same maximum per-row scalar, but not the
same score distribution. Origin 1728834538 had a difference in
magnitude-aware adjustments at gap 64 on bounded input; the other
hidden difference, origin 1729823416, quantized away.

This private probe does not show benefit from changing the readout,
or validate a new controller. It provides no basis for immediately
changing the production model. Preserve the existing sign-only
mechanism and prioritize the native learning assay; any later
evolutionary comparison needs matched costs and a fresh cohort.
The [full census](summary.json) retains every condition.

Recompute: `python3 -BS -m examples.research.duet.autopilot.lifetime.readout.probe`.
