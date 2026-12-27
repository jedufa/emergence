# Does the population keep a response that has stopped paying?

The first 96 paired origins established that the two-tick and one-tick signals can both influence decisions after transfer. Removing one selective pressure is a different question. A response can coexist with a second one while both are useful yet disappear when only the other pays. Use absence.cpp and absence.py at this commit. One old development origin was used for a technical check. Do not reuse it here.

## Design

Use 80 fresh paired origins, source seeds 860000029 + 2053i and host seeds 870000019 + 2111i for i from 0 to 79. Cycle through the four sign conventions as in [the first protocol](PLAN.md). Use its sequential schedule for 14,400 ticks. From the same endpoint, copy each origin to the eight conditions below. Always keep both input streams visible. Vary only the risk attached to each sign and, in one arm, new mutation. Keep the extra clearance every tick.

| Condition | Exposure in the next 6,144 ticks |
| --- | --- |
| both | Both hazards still apply in full |
| only_b | No A hazard. Full B |
| only_a | Full A. No B hazard |
| neither | Both hazards absent |
| no_mutation | Same as only_b with native and circuit mutation disabled. Sexual reproduction, segregation and recombination continue |
| uniform | Full B and one quarter chance of A hazard when A is unfavorable |
| front | Full B. Full A for the first 1,536 ticks, then none |
| pulses | Full B. Full A for the first 128 ticks of each 512-tick period, then none for 384 ticks. Twelve periods |

The last three schedules have the same integrated A probability over ticks. Actual harvest opportunities, exposures and deaths can differ. The final A pulse is closer to the test than the front-loaded block. This comparison includes recency as well as frequency. A hazard-free site still has the ordinary energetic, ecological and demographic constraints of W32.

Record source counts before the split and cumulative counts after 512, 3,072 and 6,144 ticks. Before and after the intervention sample whole genomes into the same fresh recipient world, as in the first protocol. Probe the action grid, then expose recipients to both hazards for 1,800 ticks with both types of new mutation disabled. Also restore both hazards in each continuing source for 1,800 ticks with normal mutations on. Score all starts, including extinct donors, which yield standard founders with zero circuit. Distinguish loss of the source population from loss of usefulness in a living donor.

## Paired comparisons

Use the following twelve differences. Survival means the recipient is alive at tick 1,800, except for the last comparison. The action scores are measured before any recipient evolution.

1. Both minus only B on survival.
2. Both minus only A on survival.
3. Both minus neither on survival.
4. Both minus only B on the A response at lag 2, conditional on favorable B.
5. Both minus only A on the B response at lag 1, conditional on favorable A.
6. No mutation minus only B on survival.
7. Uniform minus only B on survival.
8. Pulses minus only B on survival.
9. Pulses minus front on survival.
10. Pulses minus uniform on survival.
11. Pulses minus only B on the four-case joint probe.
12. Pulses minus only B on survival of the continuing source after both hazards return.

Use 20,000 common paired resamples of 80 complete origins with NumPy default_rng(86837). Report each effect with a two-sided Bonferroni percentile interval from tails 0.025/12 and 1−0.025/12. Treat a lower bound above zero or upper bound below zero as directional evidence for that endpoint only. No replacement, survival filtering, data-dependent stopping or choice of a favorable schedule for a new claim. Repeat interrupted cases with their original inputs. Other measurements are descriptive.
