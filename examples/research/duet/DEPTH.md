# Two decisions about longer forecasts

Moving the second sign from one tick back to three removed the option of using it directly. Both useful signs now have to pass through the recurrent network. The harder problem was acquiring a successful response before populations died. Giving populations an intermediate period of selection raised the transfer count from **24 to 50 on the same 96 origins**. The proposed ordering of signal pressure did not show a reliable advantage over both alternatives.

## Discovery

The longer pilot used 96 treatment rows on four starts. Three succeeded on two distinct starts. [Tracing those circuits](wiring/README.md) revealed a possible solution. Store the older B sign, combine it with the next A and delay the combined decision. A single link could eliminate the B effect almost entirely while keeping a large A effect. These were selected successes. A second screen explored opposite changes in hazard strength and gave eight successes in 80 treatments on four starts.

## A prospective timing test

[Plan and thresholds](ORDER.md) committed at [16112b2](https://github.com/jedufa/emergence/commit/16112b2be7e34851f1e40da8f68f7b94db7e1687). Start all 52 coefficients of a four-unit ternary network at zero. Keep the two incoming streams independent, with a new pair each tick. Use the same environment for all three profiles within each origin, except for the risk attached to each sign during the first four stages. Select for 25,200 ticks and then test new founder populations for 1,800 ticks. The table counts living populations from all 96 starts.

| Earlier pressure | After 19,200 | After 22,800 | After 25,200 | Transferred | Mean breeding children after transfer |
| --- | ---: | ---: | ---: | ---: | ---: |
| More on B3 | 89 | 36 | 24 | 24 | 2,019 |
| Equal | 95 | 26 | 16 | 16 | 1,484 |
| More on A2 | 96 | 10 | 10 | 10 | 1,045 |

All living donors established. Under the B3 profile, **zero** survived any of five retimings, either unrelated input, or cutting recurrence. Under equal pressure there was one survivor with B moved to lag 2. At the B3 snapshot 1,616 of 24,576 transplant founders from 22 origins gathered exactly for the safe pair in more than half of the 112 tested contexts. These probes started with empty earlier state. They are distinct from the tests of every reachable earlier state below.

| Paired effect for the B3 profile | Mean | Family interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| Survival vs A2 profile | +14.6 pp | −1.0 to 30.2 | 23 / 64 / 9 |
| Survival vs equal | +8.3 pp | −7.3 to 24.0 | 20 / 64 / 12 |
| A2 response above either neighboring lag | +7.24 pp | 3.42 to 11.79 | 23 / 72 / 1 |
| B3 response above either newer lag | +6.91 pp | 3.23 to 11.30 | 23 / 72 / 1 |
| Breeders vs best alternate timing | +1,651 | 906 to 2,460 | 24 / 72 / 0 |
| Breeders vs best unrelated input | +1,654 | 910 to 2,466 | 24 / 72 / 0 |
| Breeders vs cut | +1,688 | 926 to 2,516 | 24 / 72 / 0 |

All five behavioral tests met their criteria. Neither comparison of training design met the adjusted threshold. The loss of 53 of the 89 populations at the next increase in pressure motivated a longer intermediate stage.

## Giving evolution another 9,600 ticks

The first 16 earlier origins were reused for exploration. In the order of the nine schedules in bridge.cpp, the transfer counts were 5, 9, 7, 12, 10, 7, 3, 6, 6. Curve 3 led here. We committed a [new independent comparison](ESTABLISH.md) at [380cfb3](https://github.com/jedufa/emergence/commit/380cfb344e0ccbf05df452301f8ea271d6d5d571) before running 96 fresh starts.

All four paths split from the same state after 19,200 ticks. At that point 91 were alive. Columns count survivors out of the original 96. Risk is conditional on an unfavorable sign, in units of 1/1,024.

| Intermediate risk A / B | After interval | After 672 / 672 | After full exposure | Fresh transfer | Mean breeding children in transfer |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0. No extra time | 91 | 32 | 24 | 24 | 2,035 |
| 1. 512 / 512 | 88 | 77 | 50 | 50 | 3,861 |
| 2. 592 / 496 | 72 | 66 | 45 | 45 | 3,427 |
| 3. 496 / 592 | 88 | 76 | 51 | 50 | 3,825 |

Origin 930133468 reached the end of curve 3 and then failed in the recipient. The successful 50 ended at the 512-agent cap. Replacing A or B with unrelated inputs killed every recipient on all four curves. Every retiming and the feedback cut on curve 3 ended with no living agents. At ordinary clearance just 3 of 96 lived. One extra removal every fourth tick left 21. For these ecological interventions, only the recipient changed.

| Paired effect for curve 3 | Mean | Family interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| Survival above 50% | +2.1 pp | −11.5 to 15.6 | 50 / 0 / 46 |
| Survival vs direct | +27.1 pp | 15.6 to 39.6 | 26 / 70 / 0 |
| Survival vs flat | 0.0 pp | −13.5 to 13.5 | 12 / 72 / 12 |
| Survival vs reversed | +5.2 pp | −6.3 to 17.7 | 12 / 77 / 7 |
| Breeders vs best alternate timing | +3,448 | 2,542 to 4,312 | 51 / 45 / 0 |
| Breeders vs best unrelated input | +3,459 | 2,548 to 4,326 | 51 / 45 / 0 |
| Breeders vs cut | +3,530 | 2,599 to 4,414 | 51 / 45 / 0 |

Every success on the direct path also succeeded on curve 3. Its gain was positive in all four sign conventions. The two paths with 50 surviving transfers succeeded on different origins in 24 cases. A majority in future starts is unresolved. The direct branch is shorter, so the comparison changes duration, experience, opportunity for mutation and random trajectory together. Curves 1 to 3 have equal durations. Similar results for two schedules weaken the rationale for insisting on exactly 496 / 592.

The intervals in each table use 20,000 paired whole-origin bootstrap resamples with two-sided Bonferroni tails across that study's seven effects. They do not cover the whole sequence of exploratory design choices. The two sets of 96 are independent. Population size, harvest and reproduction refer to a constructed W32 task.

## Follow-up

The [complete founder census](reachable/README.md) tests every reachable history, including failures.
