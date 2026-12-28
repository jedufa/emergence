# Independent mission accounting

Run this from `autopilot/` after the ordinary mission audit, once the runs
have finished and their results are open for review. Supply complete local
mission directories with original observations, receipts and reports.

```sh
python3 -BS -m crosscheck RUN1 RUN2
python3 -BS -m unittest crosscheck.test_crosscheck
```

The first command writes JSON to standard output. A failed check exits with
code 2. A single directory also works. In Python, `crosscheck.check(path)`
returns one run's dictionary. Pass a list of those to
`crosscheck.aggregate(reports)`. Aggregation rejects overlapping founder
blocks and mixed engine or controller revisions.

The checker uses the Python standard library. It opens the supplied runs
and, for missions with a recovery stage, the fixed model in
`release/A/rules.json`. It never starts workers, replays a simulation,
imports the decision code or writes to mission directories. Tests use the
project's producers to create small synthetic examples in temporary storage
with process creation disabled.

## What the counts mean

- `distinct_founders` counts all scheduled populations, including those
  that died before challenge. `distinct_challenged_origins` counts entrants.
  `distinct_followup_origins` counts the union receiving any extra measurement.
  Stage populations can overlap.
- `challenge_arms` is twice the entrants plus paid follow-up executions.
  Each entry contributes its observed ticks and agent decisions, including
  replays. `measured_ticks` and `measured_decisions` also include development
  once per founder. Reconstruction, failed attempts and I/O are excluded.
- `challenge_keys` counts distinct requests by founder, field and intervention.
  Equivalent original controls include independent implementations, event
  traces and original shams. The checker compares their full recorded branch
  windows. Overlapping pulses must also agree on timing statistics. The later
  observer gets the repeat count. Two distinct requests can produce identical
  outcomes and share the same history.
- `recovery` reports eligible contexts and errors for the frozen rule. It
  recomputes every candidate rule's predictions from the sustained branch
  and checks that the release arms share their pre-restoration censuses.
- `repeat` distinguishes discovery origins, origins with a reversal, the capped
  selection, all eight field contexts per target, and the matched subset.
  A match requires intact survival and sustained failure. Both directions and
  both types of tie remain in the matched denominator. The per-origin breakdown
  is in the individual run.
- `events` counts changes among the selected births. The four suffix tests
  per extended event share history through that birth. A complete repeat
  requires the same survival pattern across all four interventions. Failed
  shams remain in the count of tested suffixes.

The checker compares recorded observations and receipts. The ordinary audit
still checks the journal, study policies and generated interpretations.
Agreement cannot establish unrecorded state, statistical independence,
causality or generalization to other founders.
