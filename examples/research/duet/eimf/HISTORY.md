# Reconstruct the historical W32 evidence

For individual explanations, extinct lineages and historical formula search,
see [Retrospect](retrospect/README.md). This reader preserves the earlier
aggregate evidence and its original definition of a history effect.

The [historical reader](history.py) assembles the starting evidence for
[EIMF](../../../../docs/research/Emergence_EIMF_Design_v1.md#2-starting-evidence-and-limits)
from archived CPU results. It reads local files in
[Autopilot's lifetime archive](../autopilot/lifetime/) and writes nothing.
Run from the repository root with Python 3.10 or later.

```sh
python3 -BS -c 'from examples.research.duet.eimf import history as h; print(h.markdown(h.build()))'
```

`build()` returns a JSON-compatible dictionary. The archive is fixed at
`52e419e26791536ec307ab60bc8e47c72093d0b7`. Paths in `source_sha256` resolve
relative to the lifetime archive. A missing file, changed digest, mismatched
subject, incomplete branch grid or inconsistent countercheck raises
`ValueError`. A new archive needs a separately reviewed input revision.

## What the counts mean

| Section | Reconstruction | Interpretation |
|---|---|---|
| `cohort` | [Original assignments](../autopilot/lifetime/reversal/data/) joined to [living entries](../autopilot/lifetime/living/data/origins.csv) by origin, family and selected UID | 512 assignments, 384 early extinctions, 128 sampled at tick 57,596 and two further losses before tick 57,600. |
| `detached` | [All roster measurements](../autopilot/lifetime/rosters/data/) joined in original slot order | Counts members and origins separately. `gap_pass` means at least three jointly correct cue probes at either gap. `screen` requires performance on both histories and both gaps. |
| `detached.countercheck` | Members meeting both informative accuracy cutoffs matched by origin and UID against the [exploratory control receipt](../autopilot/lifetime/rosters/data/countercheck.json) | Repeating choices under a stable mapping defeats the inference that high accuracy alone proves updating. The 22 cases were drawn from just two origins. |
| `detached.bounds` | [Archived feasibility proof](../autopilot/lifetime/reversal/BOUNDS.md) tied to each original census digest | Covers only the 128 ranked snapshots and tested schedules. The reader recounts exclusions and does not regenerate certificates. |
| `living` | [7,680 branch records](../autopilot/lifetime/living/data/branches.csv) keyed by origin, stock, polarity and arm | Counts every selected copy including zero exposure and records losses by matched comparison to abundant stock. Completion can include a fatal last action. |
| `history` | [Single-reading perturbations](../autopilot/lifetime/needs/data/effects.csv) | Unique entrants with at least one changed action across stocks and lags. Wide and local manipulations may be physically unreachable. |
| `access` | [Single-edit records](../autopilot/lifetime/access/README.md) with a common cold start | Counts edits and sampled individuals separately. `gained_switch` counts individuals that lacked an intact action difference and gained one on at least one edit. The five encodings reuse the same proposals. |
| `calibration` | [Synthetic repeat panels](../autopilot/lifetime/reversal/REPEAT_RESULTS.md) | Recompute the frozen criterion of six successful paired schedules out of eight, with all three summed control margins at least 26 at both changes. Control strategies share panels. |
| `controls` | [Designed policy](../autopilot/lifetime/reference/README.md) and [disk recovery](../autopilot/lifetime/durable/README.md) | Separate cohorts and questions. A supplied rule checks the environment and a restart checks continuity. |

For switched living copies, `complete_both_signs` requires completion, both
rest and gather, and surviving updates after both positive and negative
harvests in each of two post-change windows. `both_polarities` counts sampled
subjects meeting all these requirements under both initial mappings.
Scheduled correctness uses 16 choices per window per copy. The stock labels
8, 16, 32 and 64 describe stock after site update. Abundant denotes a
pre-update supply of 512.

The archived data predate the proposed living threshold task. They cannot
establish a three-scent response on complete living histories, the effect of
an omitted second change or independent replication. Historical controls
remain development evidence. No verdict above this scope follows from a
successful recount.
