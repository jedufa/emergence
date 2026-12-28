# Can three restoration tests expose a wrong forecast?

**The two endpoint tests create a blind spot.** In all seven calibration histories, restoring the third reading after 256 ticks led to survival and restoring it after 512 led to extinction. Whichever single interior duration the controller buys, the three outcomes in time order must be survival–survival–extinction or survival–extinction–extinction. Neither sequence can reveal a shorter fatal pulse followed by a longer successful one.

The full five-duration grid shows exactly that reversal twice. Origin 2255053511 died at 384 and recovered at 448. Origin 2251240209 died at 320 and recovered at 384. Each duration starts a separate branch. These comparisons do not represent revival after extinction within one branch.

## Calibration check on A

Of 512 starts, 109 reached the challenge and seven met both selection conditions on the original field. The model fitted to A predicted survival if at least 26 agents held 60 energy units or more at restoration. The complete grid found five histories with one wrong prediction each.

| Strategy | Contexts exposing an error | Missed error contexts | Pulse queries | Ticks including controls |
| --- | ---: | ---: | ---: | ---: |
| Fixed midpoint | 2 of 7 | 3 | 21 | 295,719 |
| Nearest cutoff | 1 of 7 | 4 | 21 | 267,121 |
| Adaptive | 1 of 7 | 4 | 21 | 267,121 |
| Complete grid | 5 of 7 | 0 | 35 | 431,941 |

All adaptive choices matched nearest because the two anchors disagreed every time. The lower tick count largely reflects shorter failed histories. A informed the policy and the fitted cutoff. These numbers check implementation and expose limitations. The locked [protocol](PLAN.md) and [policy](policy.py) stay unchanged for subsequent cohorts. A future design targeting reversals should allocate at least two interior tests when the outer results split this way.

## Run or audit offline

Use Python 3.10+ from the autopilot root. Each cohort needs its own completed release and survey, plus the A rules. Supply any combination of letters A through E for which these data are available.

```bash
python3 -BS sampling/run.py A --audit
python3 -BS sampling/test_sampling.py
```

Omit `--audit` to create missing reports for a completed cohort, for example `python3 -BS sampling/run.py B`. Existing reports must match exactly. With `--audit` no reports, locks or temporary files are created. The reader checks the source journal chain, control trajectories, forecast ordering, published summaries and matched prefixes. It assumes the upstream simulator and raw records have passed their own checks. This utility runs no simulation.

* **report.json** separates original from additional fields, tracks failed controls, reports exact origin-weighted fractions and gives adaptive wins and losses at the context level. A null fraction means no eligible origin.
* **contexts.json** includes skipped fields, control ticks, purchased third probes, decision reasons and each strategy’s score. A matched context is an origin and field with intact survival and sustained-loss extinction.
* **pulses.csv** records each measured pulse once. Strategy step columns show query order. A blank means the policy never saw that outcome. Margins use twice the signed distance from the cutoff. The full grid is available only to the evaluator.

The outcome broker presents one new answer at a time to the selector and rejects repeated, unavailable or fourth queries. All three schedules operate on the same recorded histories. The data were generated once at the full cost. Candidate costs describe replayed allocations, not additional observations or measured wall-time savings.
