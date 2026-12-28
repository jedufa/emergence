# Duet overnight science compendium — local Codex operator

**Owner approved approximately 12 hours of GPU science. No GPU development,
CPU simulations, kernel changes or tuning campaign.** This is a new, frozen,
exploratory research campaign on the promoted GTX 1660 Ti vector4 route.
Assignment and analysis code are in [run.py](run.py). Read
[production scope](../README.md), [promotion](../PROMOTION.md) and
[operations](../OPERATIONS.md) before launching.

## Scientific questions, fixed in advance

Each round assigns 4,096 distinct founder keys to each of three independent
studies (12,288 distinct origins, 385,024 result rows). Every arm includes
all assigned early extinctions. The first three stages share founders; B
and C do not share founders with A or each other. Modes: blank structural
growth (0), physical copy (1), and independent random signs (2).
No mutation recipe is selected on the basis of interim survival.

| Stage | Development | Matched conditions per founder | Question |
|---|---:|---:|---|
| A14/A28/A57 | 14,400 / 28,800 / 57,600 | each 3 modes × 2 interventions | At what developmental age do survival and dependence on the third balance emerge? |
| B | 57,600 | 36 | Does evolved memory survive independent food fields, and is the benefit lost when a specific reading or copied link is removed? |
| C | 57,600 | 40 | Does breaking inherited strands disrupt a beneficial delay, or can the function survive exchange? |

All challenge horizons are 14,400 ticks. A uses the home field and compares
intact with third-balance substitution (action 4). B uses the home and two
independently keyed novel food fields, with intact and third-balance
substitution in every mode; copied/random-sign modes additionally receive
all-mark, third-row-only, and outside-third-row withdrawal. C uses a novel
field, all five challenge transmission laws (intact, rare switch, independent
row switches, shared block draw, inactive-position control); every mode has
intact and third-balance substitution, and both marked modes also have
all-mark withdrawal. Cross-law comparison on mode 0 is an inheritance
control, not an expectation that its final hash is unchanged.

Predeclared primary contrasts: A, paired longer vs shorter schedules and
paired substitution; B, intact copy vs both controls, robust survival
across all three fields, within-mode withdrawal and substitution; C, each
law vs whole-strand inheritance and each law's founder-level difference
in substitution effect relative to whole-strand inheritance. The script
reports counts of paired gains/losses/both/neither, signed interaction
counts, entry and endpoint census, and a bounded deterministic list of B
founders surviving all three intact fields but losing at least two under
substitution. These are candidates for **later CPU mechanistic work**;
do not change the ongoing GPU assignments to chase them.

A horizon comparison changes age and the absolute onset of the challenge;
it does not isolate a particular molecular circuit. Across-field results
test only this ecology and the selected changes. Removing marked entries
is a network intervention, not direct proof of a particular calculation.
The current GPU cannot run the newer personal harvest sensors, recurrence,
two-/three-/four-phase variants or mutable delays. Do not port these during
this campaign. The next ChatGPT thread develops them on CPU separately.

## Execute

On the owner's GPU machine, fetch latest main, use a clean **dedicated**
checkout at the commit containing this guide and retain it unchanged until
audit. Do not touch the previous completed campaign or other worktrees.
Inspect free disk, CUDA 12.4 / compatible GCC 13, device and existing GPU
jobs. Use the existing compatible CXX compiler selection if necessary.
No network/service installation is needed. Verify repository history and
local private assignment inventories before launch: reserved founder bands
are 1,900,000,000 / 1,910,000,000 / 1,920,000,000, and novel field bands
1,930,000,000 / 1,940,000,000 / 1,950,000,000, each with offsets 0 through
1,048,575. The script checks published numeric CSV identifiers, earlier
registered schedules, historical CUDA rows and seed lists; private archives
are not available to the preparing agent. Stop on any collision. Never
silently change the seeds or reuse an earlier analysis root.

From the dedicated checkout:

    P=examples/research/duet/experience/cuda/overnight
    # Set DATA_ROOT to the existing high-capacity experiment storage directory.
    : "${DATA_ROOT:?Set DATA_ROOT to the local campaign storage}"
    (cd "$P" && python3 -BS -m unittest -v test_run)
    # Optional complete offline first-round plan preview (a separate new root):
    python3 -BS "$P/run.py" --root "$DATA_ROOT/duet-night-preview-20261228" --plan-only
    # Actual campaign (new root; no other GPU campaign running):
    ROOT="$DATA_ROOT/duet-night-science-20261228"
    python3 -BS "$P/run.py" --root "$ROOT" --device 0 --hours 12

Local Codex should launch the final command in a durable detached user
session/service with stdout and stderr logged **outside** the new root;
use just one scheduler. Hold the checkout fixed. The script performs the
standard 512-row vector4 rehearsal automatically (18 historical rows,
pause/resume and completed-run repeat) before starting the twelve-hour
clock. It uses the hardware-verified route without changing source. It
requires compute capability 7.5 and uses the existing 2,304 MiB cap and
K=64 with GPU temperature/free-memory guards and allocation fallback in
the production runner. Batch widths are aligned to matched founder arms
(8,190 / 8,172 / 8,160); adaptive allocation or restart may split a group,
but analysis joins complete groups across receipts.

The budget is elapsed wall time starting after rehearsal, including
compilation, verification, analysis, pauses and downtime. The fixed stages
rotate A/B/C priority each round. The script stops requesting new work at
the deadline and lets the active verified batch finish; normal overrun
should be one batch plus audit, but the existing per-batch hard limit is
two hours. GPU rehearse, startup and hardware cooling are not predictable.
No throughput or count is promised. At the previous 5.46 million logical
ticks/s, 12 hours would correspond to about 236 billion logical ticks
on the *previous* workload, not this design. Extinction, grouping,
compilation and law effects will change it. Up to 256 rounds are registered,
generated lazily. Do not extend the budget or start a new round afterwards.
The runner demands 20 GiB free before launch; the production guard stops
before using its final 2 GiB reserve. Monitor free space and temperature
as usual; do not override the guards.

### Stop / resume / audit

    python3 -BS "$P/run.py" --root "$ROOT" --status
    python3 -BS "$P/run.py" --root "$ROOT" --stop
    # After stop or reboot, only if the original deadline remains:
    python3 -BS "$P/run.py" --root "$ROOT" --device 0 --hours 12 --resume
    # Once stopped, no GPU required:
    python3 -BS "$P/run.py" --root "$ROOT" --audit

A stop is graceful; during rehearsal it takes effect after the rehearsal.
Inspect the active child's status and worker log for progress. A restart
requires the same source, configuration, selected GPU UUID and saved
deadline; it verifies each saved child before continuing. On a failure
preserve logs and partial evidence, report the error rather than patching
or skipping the control. Run the audit only after the workers stop.
It takes a shared lock, verifies registered child evidence in order and
prints the rebuilt summary to stdout without changing the saved reports.
Redirect stdout outside the campaign directory if you need a copy.
A report without its child evidence fails verification. The original
816541d design is also accepted for read-only audit. Always resume on
the exact version that created the run.

## Return to ChatGPT

Keep the entire root on local storage: manifest.json, rehearsal/,
immutable plans, child inputs, launch receipts, chunks, worker logs,
failed-work evidence, per-stage report.json, matched maturation reports
and summary.json. No raw science data goes into public GitHub. Give the
next thread the final summary.json, selected best replay identities and
a concise report with elapsed time, verified result count, physical and
logical ticks, complete stages/waves, paired effects, and failures. Give
the original immutable root and source commit so later investigators can
request specific files. Preserve partial stages; combined estimates use
fully completed stages only, and the maturation contrasts use all three
complete matched stages. A partial batch is never a new independent
founder. Different stages can have different complete round coverage.
Avoid treating repeated conditions or fields as independent populations.
This time-limited exploratory campaign does not freeze a fixed sample size:
report counts and effect sizes rather than nominal confirmatory p-values;
a future independent fixed-size study should validate selected hypotheses.

## Preparation status

Offline plan generation and reservation checks and synthetic matched
analysis tests are provided. No simulation or CUDA execution occurred in
the preparing environment. Rehearsal is mandatory. The promoted production
adapter remains unchanged, and the full overnight orchestration has not
yet been exercised on the real device.
