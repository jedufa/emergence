# Can the constructed controller handle unseen schedules?

The deliberately designed six-row controller below succeeded on a
selected development case (level 12014). Freeze the exact controller and
test new schedules away from that example. The synthetic schedules have
no connection to the founding keys of any historical worlds. This tests
the controller architecture and the diagnostic. It cannot establish
evolutionary accessibility, fitness or prevalence.

## Frozen readout

Each strand has 90 positions. The second strand is zero. The first
strand is zero except for the following zero-based index and value pairs.

| Value | Indices |
| --- | --- |
| +1 | 0, 7, 19, 33, 43, 49, 63, 65, 67, 70, 79, 85 |
| −1 | 9, 10, 36, 61, 77, 81, 83 |
| +3 | 59 |
| −3 | 29 |

Use diagonal recurrence, gain 96, fixed base scores
(0, −32, −32, −32, −32, 192, −32) and first maximum. Initialize from
six zeros with seven readings of 41. Verify the resulting state
(41, −41, 0, −82, −82, 41). No further fitting or choice of winner.
The controller sees the usual two scalar cue readings before each
decision and only the resulting feedback afterwards.

## Schedule and control arms

For panel i from 0 to 99, use eight consecutive synthetic generator
indices beginning at 58,100,001 + 8i. Use both polarities and the
original branches, clocks, feedback, gap range and timing in each case.

1. Unrestricted level using the original assignment generator.
2. Unrestricted order using the original assignment generator.
3. Threshold-only level using the level packet and timing unchanged.
   If cue 0 is initially valuable, assign (0, 1) to gather. Otherwise
   assign (2, 3). The other polarity always complements it.
4. The same threshold-only level with all six private values cleared
   just before the first cue. Test dependence on supplied preparation.

Apply [v1.1](../reversal/PAIRED_PLAN.md) and
[v1.2](../reversal/REPEAT_PLAN.md) unchanged. Count both post-change
windows, joint gap successes, both positive proxy nets, original screen,
paired success, number of complete panels and repeated success. Keep
each failed schedule in all aggregate contrasts. Tabulate the four gap
parity combinations for the threshold condition because a negative
self-link can reverse direction every tick. Report the first pair too.
Use independent scalar generation, replay the full readout in both
native actor builds and require exact output agreement. These are matched
conditions of one synthetic strategy. Never pool them as replications.
Keep the development examples separate.
