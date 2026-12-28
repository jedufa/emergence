# Reversal v1 · 512 fresh origins

**A past consequence can change a future choice while the current cue
is ignored.** One individual switched its action on all eight matched
probes. For a given history and interruption it chose exactly the same
action for all four cues. None of the 512 assignments produced a case
that passed the [registered screen](PLAN.md). This is a fixed-score
CPU diagnostic. A living animal would have changing physiology,
location and motor scores. The [living probe](../ecology/README.md)
addresses different questions.

The subsequent [feasibility checks](BOUNDS.md) rule out a screen pass
for every sampled snapshot under this exact protocol, even with arbitrary
feedback in the tested range. Interpret the null result accordingly.

## Coverage and mechanism

Each origin is counted once. The Assist planner reserved separate
lists for the two task families, checking indexed public and available
additional reservations. Each origin developed in both native builds.
Every census, capture, ranked UID, terminal frame and private trace
digest agreed. There were no execution losses or replacements. The
two builds and all within-individual copies are paired replays.

| Count | Repeated level | Ordered pair |
| --- | ---: | ---: |
| Assigned | 256 | 256 |
| Extinct before sample | 186 | 198 |
| Reached sample but no eligible agent | 0 | 0 |
| Age 7–128, one per world | 70 | 58 |
| With at least one inherited row | 55 | 51 |
| Any path driven by the receptor | 23 | 23 |
| Driven path with self-feedback | 14 | 13 |
| Both task actions possible under relaxed signs | 4 | 10 |
| Both possible after common inputs under relaxed signs | 4 | 4 |
| Used more than one action during the informative trajectory | 1 | 2 |
| Opposite histories changed hidden values after a gap | 7 | 7 |
| Changed scores after a gap | 7 | 5 |
| Changed a winner after a gap | 1 | 0 |
| Screen passed | 0 | 0 |

Reachability here is an **upper bound**. We allow all sign combinations
for driven rows and set undriven rows to zero, then run all seven scores.
A feedforward path can carry history for at most six common inputs,
so only driven loops and their downstream rows may differ after the
interruption. Enumeration groups states by the signs that must match.
Actual cue sequences and shared inputs constrain them further. Even the
relaxation rules out a dual-action post-gap response for 120/128 copies.
The unobserved ability of early losses is unknown.

Zero yields in each 256 give a descriptive per-family 95% Wilson
interval of 0–1.48% under an exchangeable-origin interpretation. Among
tested individuals those intervals are 0–5.20% and 0–6.21%. These are
feasibility estimates. No evidence of general absence follows.

## Scored behavior

Only the two prespecified 16-opportunity windows per sampled copy
contribute to the reversal totals. Each window is broken into eights.
All other choices remain in the full trajectory.

| Informative arm | Level | Order |
| --- | ---: | ---: |
| First change, first and last eight | 272 + 274 / 1,120 | 232 + 234 / 928 |
| Second change, first and last eight | 276 + 270 / 1,120 | 230 + 230 / 928 |
| Never reached six of eight, by change | 66 and 66 | 54 and 55 |
| Hits across all 64 choices per individual | 2,175 / 4,480 | 1,845 / 3,712 |
| Actions other than rest or gather | 128 | 8 |
| Net proxy across all choices | −130 | −22 |
| Correct on both opposite histories, frozen probes | 4 / 560 | 0 / 464 |

A balanced task gives a constant rest or gather policy 8/16. Correctness
near half therefore needs little explanation. The two conditions
carried different tasks and independent founders. Do not rank the tasks
from these totals. Frozen probes, repeated choices and controls are
nested observations. No extra founder replication comes from the
3,676,436,637 developmental agent decisions or 249,800 checked scalar
updates in the primary copy set.

## The one changing winner

Founding key 1782673448, UID 166592, had four rows. Under the informative
assignment the last choice before change one was rest. It had base
scores 456 for rest and 782 for gather. The first hidden value was
+120, making final scores 648 and 590. Feedback was 84. On the first
choice after the change the same repeated cue arrived. The first
value was −36, and scores became 264 and 974. The agent gathered.
The first value had already become −36 after feedback. No change
announcement was supplied.

This apparent response is misleading. It achieved 10/16 and 10/16,
ending with 6/8 and 2/8, for net −2 across all 64 choices. Shuffling
feedback preserved both 10/16 scores. After 22 neutral readings it
gathered for every cue under one history and rested under the other.
After the second gap of 25 readings those choices swapped. Only two
of four matched pairs were right at each gap. Clearing state made both
copies gather for every cue. Removing diagonal terms throughout gave
constant rest. This merits a mechanism check, without credit for learning.

## Replay

The frozen [level](level/spec.json) and [order](order/spec.json) plans,
[aggregate receipts](data/summary.json), [level decisions](data/level-assay.jsonl)
and [order decisions](data/order-assay.jsonl) cover every origin. Each
tested row stores order, mapping, gap lengths, changes, UID, original
age and site, seven-way actions, feedback (+ is 84, − is 12 and dot
is 48), timing windows, margins and trace digests. The census lines
store the initial states, both strands and fixed motor scores.
Elapsed update counts belong to the assay. Native ages do not advance.

Run from repository root. Full redevelopment uses an empty external
directory. Its cache is tied to transformed sources. The second build
requires the first build's receipts.

```sh
M=examples.research.duet.autopilot.lifetime.reversal
R=examples/research/duet/autopilot/lifetime/reversal
python3 -BS -m unittest "$M.test_reversal" "$M.test_paired" "$M.test_repeat"
python3 -BS -m "$M.study" "$R/data"
python3 -BS -m "$M.controls" "$R/data" --split held-out
python3 -BS -m "$M.paired" "$R/data" --split held-out
python3 -BS -m "$M.repeat" "$R/data" --split held-out --workers 2
work=$(mktemp -d)
python3 -BS -m "$M.census" "$work" --mode main --workers 4
python3 -BS -m "$M.census" "$work" --mode alt --workers 4
python3 -BS -m "$M.study" "$work" --record --trace "$work/traces"
cmp "$work/summary.json" "$R/data/summary.json"
```

The optional trace contains one line per scalar update with reading,
all hidden values, all seven final scores and winner. Its input file
has one line per uninterrupted trajectory or disposable fork. The
dense oracle generates closed-loop inputs. Independent native replay
must match every hidden value, score and winner at each update, hence
also the decisions that generated those inputs. The two gap branches
have independent forks before any new feedback. Sham and reset pairs
have explicit equality checks.

See the [independent review](../reversal_review/README.md) and the
separate synthetic [v1](V1_RESULTS.md), [paired](PAIRED_RESULTS.md) and
[repeated](REPEAT_RESULTS.md) calibrations. Synthetic observations
never enter this census.
