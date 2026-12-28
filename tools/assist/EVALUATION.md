# Measure whole tasks with paired sessions

Use `evaluate` when you have reviewed local Codex sessions, acceptance
records and evidence checks. It reads those files offline. It cannot
establish that tasks were independent, assign work, estimate allowance
from tokens, or issue an A/B decision.

Follow the [manual protocol](../actors/CONTEXT_EFFICIENCY_AB_PROTOCOL.md).
Select real comparable tasks before seeing their outcomes. Use at least
six, including two small mechanical packages, two medium multi-file packages,
a repair and a review or qualification. Match the starting revision, model,
instructions, evidence and acceptance criteria within each pair. Alternate
which workflow goes first. Keep each run independent, including review.
Retain the full protocol records separately, including the treatment steps,
duration, manual observations, failed attempts, defects and recovery checks.

## Private input

Keep the JSON file and JSONL sessions outside the source checkout. Use a
private directory with read access limited to the operator. File names
resolve relative to the JSON file, or supply absolute paths. Include every
complete, distinct session for the assigned task on each side, including
failed attempts, retries and follow-up review. Never reuse a session for
another task or include nested exports of the same work.

This illustrative record has no measured allowance. Add one item per
independently matched package to `pairs`.

```json
{
  "schema": "assist.evaluation.v1",
  "pairs": [
    {
      "id": "study-01",
      "class": "research",
      "kind": "review",
      "first": "before",
      "matched": true,
      "before": {
        "sessions": ["original.jsonl", "retry.jsonl"],
        "accepted": true,
        "allowance_pct": null,
        "critical_misses": 0,
        "defects": 1,
        "failed_reviews": 1,
        "recovery_failures": 0,
        "retries": 1,
        "rework": 1
      },
      "after": {
        "sessions": ["assisted.jsonl"],
        "accepted": true,
        "allowance_pct": null,
        "critical_misses": 0,
        "defects": 0,
        "failed_reviews": 0,
        "recovery_failures": 0,
        "retries": 0,
        "rework": 0
      }
    }
  ]
}
```

Give each package a unique private `id` and a `class` of `research` or
`engineering`. Record its `kind` as `small`, `medium`, `repair`, `review`
or `other`. Set `first` to `before` or `after`. Confirm comparability with
`matched` only after review. Missing observations can be omitted or set
to `null`. Each side needs at least one session.

Record `accepted` once for the whole package after all attempts. Counts
are nonnegative integers across all attempts. Count critical evidence
misses against a predetermined checklist, including lost negative results,
denominator errors and omitted safety failures. Use zero only after checking.
Record `allowance_pct` only for an isolated, measured change in the same
Pro allowance unit across both sides. For instance, 2.5 means 2.5 percentage
points consumed by the entire task, including retries. Leave it unknown for
unresolved meter precision, overlapping work or an allowance reset.

```sh
python3 -BS -m tools.eiel assist evaluate "$PRIVATE/pairs.json"
python3 -BS -m tools.eiel assist --full evaluate "$PRIVATE/pairs.json"
```

## Read the comparison

- Each class has its own denominator. Reduction is 100 × (before − after)
  divided by before using summed reported cumulative `total_tokens` across
  **all** assigned sessions. Research targets 60% and engineering 50%.
  Input, cached input and output are separate counters, never added to
  estimate a missing total.
- Accepted work per 10% is ten times the number of accepted packages divided
  by total measured percentage points across **all** packages. The research
  target of 2–3× compares the after rate to the before rate. Review rejected
  work and costs per acceptance alongside reductions. Missing acceptance or
  allowance makes that side's rate unknown. A zero baseline yields no ratio.
- The target for critical evidence misses is zero. `regressions` counts pairs
  with lost acceptance or an increased issue count, even when improvements
  elsewhere offset it. Check `missing_tasks` and `partial_review_counts`
  before interpreting a total. A missing review cannot establish zero loss.
- Check the package mix, order, matching flags and recorded CLI or model
  drift. These observations cannot prove comparability. Missing session IDs
  suppress the primary comparisons. Reused IDs or content, conflicting IDs,
  decreasing counters, and edits detected during reading raise errors.
  Stale or incomplete final counters stay unknown.

The report contains counts and fixed labels. `--full` includes anonymous
records in input order. Keep both outputs private. Optional
[`EIEL_ASSIST_METRICS`](README.md) records command measurements only. A
successful read is an observation. Apply the manual protocol to the
complete evidence before drawing any conclusions.
