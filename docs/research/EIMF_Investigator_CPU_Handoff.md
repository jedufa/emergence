# CPU EIMF Investigator handoff · 29 December 2026

Resume from the CPU handoff at
[`9e45cb740753195ce5f24a0209e2d1880f6d308a`](https://github.com/jedufa/emergence/commit/9e45cb740753195ce5f24a0209e2d1880f6d308a).
The first working path is committed. A final run of the revised wrapper and
the broader regression suites are still pending. No ZIP is needed in this checkout.

## Starting point

| Git revision | Contents |
| --- | --- |
| `52e419e26791536ec307ab60bc8e47c72093d0b7` | Public design and CPU sources |
| `358928658d4db94d1c26cd3f7c2b13ee01528913` | Detached EIMF v1.1 |
| `1f2937625c0ff2634bc9e446fa19213b6e0dbe65` | Investigator implementation before this handoff |

Inspect Git status, history, worktrees and any newer implementation read-only
before selecting a base. Use a fresh branch and worktree under
`~/emergence-worktrees/`. Keep other branches, worktrees, processes, reservations,
run roots and uncommitted changes intact. Follow the selected checkout's
`AGENTS.md` and artifact lifecycle rules. Use local, low-priority, single-worker
CPU checks with fresh temporary outputs. Leave main and the parallel D4 work
alone. Do not request GPU resources, start a science campaign, use a remote
gateway or external adviser, change services or timers, push, publish, merge
or deploy.

Read the [roadmap starting point](../../ROADMAP.md#start-here),
[design sections 4, 7 and 8](Emergence_EIMF_Design_v1.md),
[middle-scent plan](../../examples/research/duet/autopilot/lifetime/needs/THRESHOLD_PLAN.md)
and [operator guide](../../examples/research/duet/autopilot/lifetime/threshold/README.md).

## What the checkpoint established

- **Software.** Fourteen new offline tests and 50 existing birth, memory
  and desk checks passed. Both operator entries reproduced the original
  demonstration summary byte for byte. The desk checked four review actions
  without scheduling anything. The constructed shift passed and the fixed
  threshold failed. Manually imposed histories establish readout capacity only.
- **Historical evidence.** The pinned stock-8 records contain 512 assigned
  origins, 128 sampled individuals and 126 entrants. Of 256 scheduled switched
  copies, 146 completed the decision schedule. Of those completers, 92 never
  gathered. They received no gathering feedback. Completion alone cannot
  establish adequate exposure in the other 54.
- **Living demonstration.** Founder `1781115216`, UID `170495`, gathered on
  3 of 32 live middle offers in four post-change windows. Only three windows
  had a surviving middle harvest followed by another middle opportunity.
  The individual rested on all four first middle probes. Continuation net
  energy differed from the scrambled control by zero in each pair. The offers
  were common, but current states differed in all four comparisons. Both
  supplied controls died on the final scheduled decision and missed their
  last probes. The timing rule calibrates the window screen only.
- **Interpretation.** The verdict was `INSUFFICIENT_EXPOSURE` and lifetime
  learning remains inconclusive. For this inherited policy at gain 96,
  the 32-point scent contrast is too narrow for a private-state change to
  flip the middle while preserving both anchors at identical current inputs
  after surviving positive-energy updates. A fixed reluctance to gather can
  prevent sampling a changed payoff. A proposed follow-up would compare
  voluntary, controlled and scrambled sampling. Keep it unscheduled.

## Prompt for GPT

Finish and validate the existing CPU-only EIMF path in Duet Investigator
within the scope above. Preserve the individual sampling rule, absolute
timing, founder and UID linkage, dependent copies, actual surviving feedback,
actions and energy accounting. Keep the assay separate from birth selection
and paired population-survival outcomes. EIMF must never determine survival
or reproduction.

1. Review [scoring.py](../../examples/research/duet/autopilot/lifetime/threshold/scoring.py)
   and [native.py](../../examples/research/duet/autopilot/lifetime/threshold/native.py).
   Test constructed and fixed policies, insufficient exposure, ties, different
   current states, fatal final decisions and damaged native evidence. Check
   source binding, calibration, sham and scrambled branches, common probes,
   benefit accounting and the effect of missing control probes. Preserve a
   valid negative or inconclusive result.
2. Run the four selected regression suites and one small demonstration in the
   final checkout. The source-digest check moved ahead of native execution
   after the initial live test. The complete revised launch still needs
   verification. From the repository root, use a fresh directory for each run.

```sh
set -eu
WORK="$(mktemp -d)"
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CMAKE_BUILD_PARALLEL_LEVEL=1
nice -n 19 python3 -BS -m tools.eiel assist regress \
  --suite assist --suite autopilot --suite consult --suite lifetime \
  --brief --logs "$WORK/checks"
nice -n 19 python3 -BS -m tools.eiel assist investigate lifetime --history --stock 8 --out "$WORK/history"
nice -n 19 python3 -BS -m tools.eiel assist investigate lifetime --controls --out "$WORK/controls"
nice -n 19 python3 -BS -m tools.eiel assist investigate lifetime --demo --jobs 1 --out "$WORK/live" > "$WORK/demo.json"
PIN="$(python3 -BS -c 'import json,sys; print(json.load(sys.stdin)["receipt_sha256"])' < "$WORK/demo.json")"
python3 -BS examples/research/duet/autopilot/lab.py investigate lifetime --audit "$WORK/live" --expect "$PIN" > "$WORK/lab.json"
python3 -BS -m tools.eiel assist investigate lifetime --audit "$WORK/live" --expect "$PIN" > "$WORK/assist.json"
cmp "$WORK/demo.json" "$WORK/lab.json"
cmp "$WORK/demo.json" "$WORK/assist.json"
```

3. Check `review/Investigator.html` and `review/book.json` through the desk.
   Verify that a proposed comparison consumes no compute. Confirm that a
   damaged copy, missing evidence or an incorrect receipt pin fails closed.
   Leave the originals intact.
4. Refresh the Autopilot checksum list if its component changes. Stage the
   reviewed changes and use `python3 -BS -m tools.eiel assist release prepare`
   to refresh repository manifests. Commit validated changes locally. Report
   the branch, hash, exact operator commands, tests and remaining gaps. Explain
   what the software demonstrated separately from what the organism did.
   Include the strongest rival explanation and next discriminating test.

Keep GPU parity, branch reconciliation, open-ended novelty detection,
scheduling optimization and formal Qualification outside this task.
