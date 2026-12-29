# Five verified GPU panels and two terminal failures

29 December 2026 · [Roadmap](../../../../../../ROADMAP.md#start-here) ·
[Panel accounting](session.json) · [Failure chronology](INCIDENT.md)

A population that survived a change to the blank controller's third
reading also survived **both** separate removal tests in the copy
branches. Neither fresh removal branch survived there. This contradicts
the [prediction](PLAN.md) of no shared successes. Only one population
survived the blank substitution across the 8,192 scheduled origins.
These are paired conditions on the same origin. The [older held
panel](../data/exception.json) still has no admissible summary.

## What holds even with missing panels?

The [block registration](HALVES.md) proposed an extra boundary after
5,120 assignments. Four panels at that boundary measured ten survival
margins and 30 of 45 structural intersections. Looking at the
[compatible counts](partial/README.md) after the interruption,
**copy has 3 to 69 more consistent wins than fresh among 8,154
nonpilot assignments**. A win requires survival in all four variants
of one growth method and failure in all four of the other. The
previous lower bound included a tie. Neither 3,072-origin group
alone has a proven lead. Cross-role keys are shared and the schedule
is fixed. This is a count guarantee for the measured schedule,
not an estimate of an independent population effect.

The right block also contains at least one origin helped by exchanging
controller material at births and at least two hurt by it, counting
survival under any of blank, copy or fresh. The left block is open.
[Earlier blocks](EARLY.md) show that the direction can change.
The [search](first/PLAN.md) for a concrete early example did not
narrow the starting interval. No failed observation informed this result.

## GPU accounting for this session

| Measure | Verified only |
|---|---:|
| Original panels | 5 |
| Assignments across repeated conditions | 215,040 |
| Native batches | 1,680 |
| Logical world-ticks | 3,004,737,032 |
| Physical world-ticks | 1,128,217,799 |
| Active batch time | 3,833.05 seconds |
| Reported elapsed and charged time | 4,108 seconds |
| Physical ticks per active second | 294,339 |
| Physical ticks per reported second | 274,639 |

The native route uses shared work and early termination. Elapsed job
time excludes preparation and analysis. There is no matched CPU timing.
The two additional failed attempts reported charges of 565 seconds and
one second. They contributed **zero** verified assignments and their
progress does not appear above. Host reconciliation of both original
jobs is necessary. A free lease alone does not clear a failed job.

## Reproduce from the checkout

```sh
m=examples.research.duet.experience.erg_memory.transfer
python3 -BS -m "$m.session"
python3 -BS -m "$m.partial"
python3 -BS -m "$m.first.scan"
python3 -BS -m unittest "$m.test_session" "$m.first.test_scan" "$m.partial.test_partial"
```

With the five original private summaries available, add
`--exports "$exports"` to the session command. The accounting is fixed
to the incident snapshot. A future recovery requires its own update
and verification against the original plan, native receipt and cursor.
