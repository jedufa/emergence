# Inspect one founder

From `autopilot/`, supply the directory of a **completed mission** containing
`mission.json`, `inbox.json`, `attention.json`, receipts and the raw records.
For a campaign containing multiple missions, inspect each mission separately.

```sh
python3 -B -m origins ROOT
python3 -B -m origins ROOT --list misses
python3 -B -m origins ROOT --list queue-misses
python3 -B -m origins ROOT --list reference-misses
python3 -B -m origins ROOT --list recovery-errors --limit 10 --offset 10
python3 -B -m origins ROOT --list all --json
```

Use the first two columns for a detailed trace. For a mission including
global index 0 these examples select the same founder.

```sh
python3 -B -m origins ROOT --index 0
python3 -B -m origins ROOT --seed 2251000001 --json
```

`--index` uses the global founder sequence beginning at the mission's
`first`. The seed equals `2251000001 + 15013 * index`. A mission's field
block number is unrelated. Listings use global founder order. By default
they show the first 20 matches and the total matching count.

## What did the earlier observers miss?

| Filter | Population shown |
|---|---|
| `issues` (default) | Review cases, errors from either indicator, combined queue misses, new reference findings or recovery prediction errors |
| `misses`, `false-alarms` | At least one indicator predicted loss for an intact survivor, or survival for an intact loss, respectively |
| `queue-misses` | Intact survivors outside the combined attention budget, even if an indicator was correct |
| `reference-misses` | Extra field pairs exposed a finding absent from the frozen adaptive decision |
| `recovery-errors` | The selected frozen rule misclassified one or more measured restoration outcomes |
| `unreviewed`, `unfollowed` | Intact survivors absent from both inbox cases and coverage, or with no paid extra arms, respectively |
| `cases`, `followed` | Inbox cases or any founder with a recorded extra arm, respectively |
| `all`, `early-loss`, `entrants`, `survivors`, `restricted` | Entire block, extinct before challenge, reached challenge, survived intact, or survived sustained substitution |

The structural forecast tests whether carriers make up at least one third
of the entry population. The behavioral forecast tests whether the recorded
signed response reaches one quarter of probes. With no probes the recorded
behavioral forecast is negative. The combined queue includes a blind
sentinel. A queue rank indicates selection for review under that simulated
budget. The study controllers make their own selections.

Entry, intact and sustained columns show living counts. A dash denotes
unavailable data or no selection. A recorded zero means no survivors.
The arms column counts paid follow-ups including control replays. Different
fields, pulses, events and suffixes can share the same founder and history.

## Inspect the evidence

Use `--json` on a single founder for census and response metrics, original
window endpoints, predictions, all four queue positions, inbox questions,
study summaries and each observation's path relative to the printed root.
The survey file contains development and both original arms if the founder
entered challenge. Reference findings compare cumulative field evidence
with the adaptive decision. Recovery forecasts include the field, duration,
selected rule, observed endpoint and error direction. Missing or skipped
studies do not count as negative results.

Every invocation checks mission accounting with `crosscheck`, validates the
survey against its raw observations and reconstructs attention and inbox
entries. This scans the mission even for a single founder. Missing required
data, inconsistent records and a busy writer produce an error and exit 2.
Use the ordinary mission audit for full journal and policy replay. This
reader never starts a campaign, compiles code, or modifies a mission.

Python callers can use `origins.query(root, seed=2251000001)` or
`origins.query(root, group='misses', limit=10)`. Run the synthetic tests
with `python3 -B -m unittest origins.test_origins`.
