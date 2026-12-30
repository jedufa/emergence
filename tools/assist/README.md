# Research and engineering commands

Use these commands by default whenever they cover a task. They keep the
working conversation small while the underlying data stays available for
checking the answer. Run from a Linux source checkout with Git and Python
3.11+. The native checks and CPU replay need a C++20 compiler. The CLI
uses the standard library and existing repository code.

```sh
python3 -BS -m tools.eiel assist resume
python3 -BS -m tools.eiel assist --help
```

The examples below abbreviate the command using this shell function.

```sh
emergence_assist() { python3 -BS -m tools.eiel assist "$@"; }
```

Read one JSON response or, for live monitoring, one JSON object per change.
Use `--full` before the command to expand details. An explicit failed check
returns 1. Invalid inputs and execution errors return 2. A successful status
read can still describe a failed campaign. Check the state and verdicts.

## Historical EIMF investigation

Use [Retrospect](../../examples/research/duet/eimf/retrospect/README.md)
to reconstruct decision rules and follow an extinct family offline.
The first command needs only the Python standard library. The second runs
a pinned historical population locally with a C++17 compiler.

```sh
emergence_assist investigate retrospect explain
emergence_assist investigate retrospect d2 discover --pool 7000984 --rule tracker --condition birth
```

The [full CPU study](../../examples/research/duet/eimf/retrospect/BATCH.md)
runs with `emergence_assist investigate retrospect batch DIRECTORY --jobs 4`.
Use a directory outside the checkout. Add `--check` for saved records only
or `--resume` to reuse completed steps.

Check the scope, denominators and payload status. Sealed results have no
execution authority. Run `emergence_assist regress --suite retrospect`
for the focused historical tests.

## CPU and GPU peer status

Use the [shared scientific lifecycle](../../docs/release/CPU_GPU_RESEARCH_TRACKS.md).

```sh
emergence_assist tracks --cpu "$CPU_ROOT" --gpu "$GPU_ROOT"
```

Repeat either flag for multiple roots. Omit a flag for an explicit
not-configured track. CPU supports consultation ledgers, birth investigators,
D4 ecology campaigns, paired campaigns, series and the delay, readings,
balance, signal, forecast and switch studies. GPU supports production and overnight campaign roots. Both return
route-specific progress with its unit and native report, not a combined count.
An unavailable root does not hide the other route. Use `--full` before the
command for detailed supervisor records. This is local, read-only status, not
an audit or launch permission.

See [measured response sizes and verification](MEASUREMENTS.md) for the
comparison with the previous tools and the limits of each claim.

## D4 CPU ecology

The [D4 campaign guide](../../examples/research/duet/d4/commands.md)
shows how to replay one published pilot founder, pause, resume and
audit its four worlds. For a read-only preview from the repository root,
save this request as `$work/request.json` in a private directory.

```json
{"schema":"duet.d4.cpu.v1","cohort":"pilot","origins":[1130115396]}
```

```sh
emergence_assist --full d4 plan "$work/request.json"
```

Only `d4 run` and `d4 resume` execute worlds. The CPU track view reports
directory counts, the writer lock, pause request and final join status.
Use `d4 audit` to validate a local run. Use `d4 evidence` for the
shipped expansion, including paired Autopilot and intervention checks,
without compiling or launching a simulation.

## Routine work with less repeated input

Run the following examples in a private working directory outside the
checkout. Keep the shell in the repository root. Read each initial briefing
before saving its checkpoint for subsequent use.

```sh
work=$(mktemp -d)
export EIEL_ASSIST_METRICS="$work/costs.jsonl"
emergence_assist resume --save "$work/start"
emergence_assist memory --save "$work/notes"
emergence_assist resume --restore "$work/start" --delta
emergence_assist memory --restore "$work/notes"
emergence_assist --full memory --lookup sensor-interaction
emergence_assist metrics
```

- Resume checks the inventory and file metadata for concurrent changes
  during capture. Use a quiet checkout or filesystem snapshot for a stable
  view. An observed concurrent edit aborts the checkpoint.
- The resume checkpoint records Git identity and the content digests of
  indexed regular files, including uncommitted changes. A version 2
  checkpoint is required for `--delta`. Paths and previous notes stay in
  the private checkpoint. Untracked contents are excluded. Review any
  dirty checkout independently. Use `--full` before `resume` for every
  changed path or to repeat the SHA of an unchanged checkout. A checkout without Git can use its own archive checkpoint.
- [Reviewed observations](knowledge.json) carry source hashes, line
  references, track and confidence. `memory` validates every citation
  before returning a filtered answer. Filters retain limitations,
  contradictions, failures and the next step for both tracks. It reports
  altered or missing source files before accepting a new checkpoint.
  Recheck the science before updating a citation. This registry is curated
  and can miss new results until a reviewer records them.
- To advance a checkpoint, add `--save NEW` to a restore and keep the new
  file only after review. Neither checkpoint replaces evidence or
  preserves uncommitted work. Protect private files and avoid sharing them.
- `EIEL_ASSIST_METRICS` or the global `--metrics-path` enables per-command
  accounting in an absolute owner-only file outside the checkout.
  The ledger stores command category, mode, exit, status, response bytes
  and elapsed microseconds including waits. It excludes argument values,
  output text, paths, prompts, model calls and the metrics query itself.
  A metrics write failure warns without changing the command outcome.
  Use `metrics --session FILE` for optional cumulative session counters,
  or `evaluate FILE` for [reviewed A/B results](EVALUATION.md) including
  retry costs, missed evidence and measured allowance if available.

For a small change, start with `code impact PATH --brief` and use
`code impact PATH --why CONSUMER` for a shortest static dependency chain.
Inspect source for conditional, generated and runtime relationships.
`regress --changed REF --brief --logs NEW_DIR` reduces a successful
mapped run to counts while retaining all logs and checks.json. Failures,
unmapped paths and skips stay visible. The admission and budget tests use
the release environment with CPU PyTorch, NumPy, PyYAML and pytest.
For a verified delivery use `release verify --branch main --ci --wait 600
--brief --receipt NEW_FILE` with an external path. Only an exact match
with a saved receipt yields the short success answer.

## Audited CPU investigations

```sh
emergence_assist power --assigned 96 128 --non-tie-rate .15 --positive-share .90 --family 1 --predicted-positive
emergence_assist investigate reversal
emergence_assist investigate reversal --case 1782673448
emergence_assist investigate reversal --replay
emergence_assist investigate delay
emergence_assist investigate delay --opportunities
emergence_assist investigate readings
emergence_assist investigate balance
emergence_assist investigate signal
emergence_assist investigate routes
emergence_assist investigate forecast
emergence_assist investigate switch
emergence_assist investigate birth "$BIRTH_ROOT"
emergence_assist investigate birth "$BIRTH_ROOT" --case 2297014846 174285
```

The [inheritance investigator](../../examples/research/duet/autopilot/lifetime/inheritance/README.md)
checks the 487 endpoint histories in the one surviving D5 fixture.
Run `python3 -BS -m tools.eiel assist investigate inheritance --case 215917`
to see the last alternative and the consequences of one changed choice.
Omit the case for a summary. Use `--full` for every unmatched UID and
evidence hashes. The slower `--replay` also recomputes all 249,344
controller comparisons in Python and the physical copy tables across
17 histories. For new native world replays use the study commands.
The immediate comparison is selected and cannot establish fitness.

The [reversal investigator](../../examples/research/duet/autopilot/lifetime/reversal/README.md)
checks 41 pinned inputs against both release inventories. It recounts all
512 assigned histories, recomputes the feasibility exclusions, and
separates the native results from the synthetic controls. Use the short
default first. Use `--case SEED` to see the action and gap evidence for a
specific assignment (including losses), or `--full` for all summaries.
`--replay` also rebuilds both native scoring adapters from the archived
census. The separate [mechanism](../../examples/research/duet/autopilot/lifetime/reversal/BOUNDS.md)
and [development replay](../../examples/research/duet/autopilot/lifetime/reversal/README.md#replay)
are more extensive.

The [matched panel](../../examples/research/duet/experience/duplication/delay/matched/README.md)
audits 576 assignments, including early losses, before reporting six
paired tests. Its two interactions repeat the corresponding harvest
contrasts because no energy-only history survived. Do not count these
as independent confirmations. Use `--opportunities` to count mutation targets
and edits including early deaths. Use the [planning calculator](POWER.md)
with hypothetical rates before opening a new study.

The readings and balance reports cover selected histories from existing
panels. For readings, compare losses and rescues with the untouched reading
**at the same timing and field**. For balance, read each pair as final
population and challenge duration. The [signal comparison](../../examples/research/duet/experience/duplication/delay/matched/signal/README.md)
uses fresh founders and a single paired test. The [entry reader](../../examples/research/duet/experience/duplication/delay/matched/routes/README.md)
checks relative score changes within the same agent. Its separate forecast
uses only the intake arm and keeps all early deaths outside the classification
denominator. Use `--full` for every founder, including early losses and
each comparison's mistakes. The [switch pilot](../../examples/research/duet/experience/duplication/delay/matched/switch/README.md)
reports outcomes for selected founders when delivery changes at the fork.
Pass a private root after the study name to verify another complete replay. Use `--full` before
`investigate` for the detailed audited record. The public counters support
table audits. Rechecking hidden cells requires the original private snapshots
or a fresh replay.

Birth inspection runs the native auditor. By default it shows the first
hit or the first screened case, limits, and up to eight additional hit keys.
Use `--full` before the command to see all cases. For read-only birth
audits and benchmarks on a fresh checkout, first run
`python3 -BS examples/research/duet/autopilot/prepare.py` from the root.
See the [autopilot preparation steps](../../examples/research/duet/autopilot/README.md).
An explicitly requested CPU replay, resume or survey extension stages
and checks its ignored copy automatically. For a historical replay run
`emergence_assist investigate birth "$work/birth" --replay`. For an
existing eligible prospect survey, use a **new** root followed by
`--from-survey SURVEY --index N --limit N` with an independently cleared
field allocation. Use `--resume` only with the same plan and source. No
agent consultation or GPU launch is involved. Keep the private campaign
and its full report for audit.

Use `tracks --cpu ROOT --gpu ROOT > "$work/routes.json"` for a baseline,
then repeat with `--since "$work/routes.json"`. A quiet reply is only a
delta. Keep the complete baseline for the next poll. The same applies
to `watch ROOT --since SNAPSHOT --brief`. Errors and interrupted jobs
remain visible on repeated checks. Use `watch ROOT --after CURSOR` for
subsequent consultation pages. A status observation is not an evidence
audit. Live CPU timing studies show progress without revealing results.
The forecast counts complete native outputs by build. It has no supervisor
lock. Use its process log to distinguish an active replay from a stalled one.

## GPU reference evidence from a CPU checkout

```sh
emergence_assist investigate archive
emergence_assist investigate archive --results "$ORDERED_CSV"
emergence_assist regress --suite archive --brief --logs "$work/archive"
```

The first command checks the 18 archived rows against the pinned references.
The second compares a header and all 18 rows in archive order, including all
43 columns. A malformed table or reordered rows fail. The regression command
builds the CPU oracle and cooperative host checks, replays the archived
cases and verifies state prefixes. Allow scratch space for the integration
checks. These commands do not execute device code or satisfy GPU admission.

## First benchmark before incremental commands

Measured on Linux using the public source tree of
[8fce353156dd](https://github.com/jedufa/emergence/commit/8fce353156dd4bef4f96ae9761fed4a0468c675a)
for the four source-based questions. The last five tasks use controlled local
examples. Every row has an executable check in [benchmark.py](benchmark.py).

| Task | Material inspected before | Before bytes | After bytes | Reduction |
|---|---|---:|---:|---:|
| Restore context | Current handoff section only | 3,168 | 1,786 | 43.62% |
| Find evidence | Literal Duet Markdown matches for signed harvest | 6,165 | 800 | 87.02% |
| Find affected code | Native source matches for spare.hpp | 530 | 504 | 4.91% |
| Analyze a result | Existing population and paired summary tables | 3,658 | 441 | 87.94% |
| Construct a plan | Spec, 256 assignments and manifest vs both receipts | 10,424 | 662 | 93.65% |
| Diagnose divergence | Two controlled 108-agent traces | 4,604 | 620 | 86.53% |
| Check progress | One subsequent unchanged status poll | 219 | 177 | 19.18% |
| Run regressions | Verbose output of ten overnight tests | 809 | 330 | 59.21% |
| Check delivery | Local and remote Git revisions on a disposable remote | 98 | 85 | 13.27% |
| **One of each** | **All nine answer checks passed** | **29,675** | **5,405** | **81.79%** |

These are UTF-8 bytes returned for specific questions. The experiment row
compares reading the resulting files to reading their verification receipts.
No earlier experiment manager is assumed. The total weights larger outputs
more heavily. The comparison omits prompts, subsequent reading, model
reasoning, caching, retries and elapsed time. It cannot establish quota or
session token savings. A targeted manual query can also be small.

To reproduce, use the revision containing this table and fetch its parent
history. Capture into a new private directory outside the checkout.

```sh
work=$(mktemp -d)
emergence_assist --full benchmark --capture "$work/pairs" \
  --baseline-ref 8fce353156dd4bef4f96ae9761fed4a0468c675a
```

The command saves report.json and nine pairs of raw and compact outputs
with SHA-256 digests in the report. Omitting `--baseline-ref` uses current
sources for both views. Temporary path lengths, Git identities, timing
strings and changing sources may affect lengths or hashes. The checks
look for particular scientific answers and the current CPU priority.
Review the questions after a handoff changes. Keep failed checks visible.

For actual session usage, follow the [paired study protocol](../actors/CONTEXT_EFFICIENCY_AB_PROTOCOL.md)
with at least six comparable completed tasks. Match source, instructions,
acceptance criteria and model, alternate order and track missed evidence,
review, rework and retries. Record any follow-up reads. Use distinct local
JSONL sessions and repeat `--pair` for each pair.

```sh
emergence_assist sessions --pair "$BEFORE" "$AFTER"
```

Only reported cumulative usage is compared. Missing counters stay unknown.
Cached and uncached input, output, tool calls, compactions and searches
before editing are separate. The reader rejects duplicate files and reused
session identifiers when present. Keep transcripts private.

## Find the next question and inspect evidence

```sh
emergence_assist resume --topic 'signed harvest' --save "$work/checkpoint.json" --note 'Check the paid sham'
emergence_assist resume --restore "$work/checkpoint.json"
emergence_assist resume --since HEAD~1
emergence_assist evidence 'signed harvest' --limit 1
emergence_assist evidence --read examples/research/duet/experience/duplication/DISCOVERY.md:59 --limit 2
emergence_assist code explain 'duet mutation' --limit 4
emergence_assist code impact examples/research/duet/experience/duplication/spare.hpp --limit 3
```

The checkpoint saves the note, topic, revision and handoff identity outside
the checkout. It cannot restore uncommitted edits. The legacy `--since`
view compares committed paths.
Evidence search ranks indexed Markdown and CSV passages with possible
caveats and manifest status. Check the source, particularly when matches
are missing, clipped or contradictory. Code navigation follows static
imports and includes. Generated and dynamic dependencies may be missed.

## Register a matched experiment and analyze every founder

Save this example as `$work/pilot.json`. Use a shared private registry for
real plans. Creation checks the indexed tables and known fixed Duet
schedules, including the full signed-copy GPU allocation. Supply private,
dynamic and unindexed identifiers as whitespace-separated integers with
`--reserved FILE`. Verification rechecks the saved plan and local conflicts.
It does not reserve the historical identifiers a second time.

```json
{"name":"pilot","backend":"cpu","first":1200000001,"stride":1009,"founders":12,"arms":["copy","sham"],"contrasts":[["copy","sham"]]}
```

```sh
emergence_assist experiment "$work/pilot.json" --registry "$work/plans"
emergence_assist experiment "$work/pilot.json" --registry "$work/plans" --verify
emergence_assist analyze --plan "$work/plans/pilot" --results "$RESULTS"
emergence_assist analyze --published outcomes/polarity_vs_energy
emergence_assist analyze --survey "$SURVEY" --write-pairs "$work/pairs.csv"
```

Creation checks known public schedules and tables, the local registry and
any supplied reservations. It cannot discover other private plans.
Verification rebuilds the artifacts byte for byte. Neither command starts
a simulation. Optional `field_first` supplies disjoint fields. Defaults are
57,600 development and 14,400 challenge ticks via `prefix` and `ticks`.
CPU results require seed, arm and active columns. Include entry_active to
report early losses and field, prefix and ticks to check those values.
For CUDA use backend `cuda` and arms such as `[["copy",1,0,0],["blank",0,0,0]]`
with corresponding named contrasts. The emitted plan.txt expects the
ordered 43-column output checked by the existing backend.

The endpoint is active greater than zero. Pair by founder, keep ties,
and adjust two-sided exact sign tests by the declared family size using
Bonferroni. This does not test interactions or prove simulator provenance.
Published analysis reruns the five-panel audit before selecting a row in
[paired.csv](../../examples/research/duet/experience/duplication/paired.csv).
Survey analysis requires [prepared autopilot sources](../../examples/research/duet/autopilot/README.md)
and an intact prospect survey. It runs the native audit, restores early
deaths and reports descriptive outcomes only.

## Investigate a failure or monitor an existing study

```sh
emergence_assist diagnose expected.csv actual.csv
emergence_assist diagnose mismatch.csv --replay-cpu "$work/replay"
emergence_assist watch "$CAMPAIGN" > "$work/snapshot.json"
emergence_assist watch "$CAMPAIGN" --since "$work/snapshot.json"
emergence_assist watch "$CAMPAIGN" --follow --interval 10 --duration 3600
emergence_assist watch "$SUPERVISOR" --after 0
```

Endpoint comparisons report the first differing assignment in reference
order. A CPU replay preserves inputs, output and boundary states, and a
disagreement still exits 1. Agent traces need seed, tick, agent and a
measurement. The earliest observed difference may follow the actual fault.
Energy excess equal to terrain cost is a clue requiring independent testing.

Monitoring never launches a job, contacts an adviser or requests a stop.
For [consultation](../../examples/research/duet/autopilot/consult/README.md)
roots, pass the returned cursor to `--after` for the next event page. Use
`--full` to see the supervisor's own report. For production and overnight
runs, status shows reported counts, worker locks and stale or failed stages.
Use [offline audit](../../examples/research/duet/experience/cuda/overnight/README.md)
after workers exit. The audit now rejects orphan reports and recomputes
totals from child evidence without overwriting the saved record.

## Test and deliver

```sh
emergence_assist regress --changed HEAD~1 --plan
emergence_assist regress --suite assist --suite overnight --suite genes \
  --suite production --suite controller --suite backend --suite autopilot \
  --suite consult --suite lifetime --suite panels --suite inheritance --logs "$work/checks"
emergence_assist release validate
```

Use a temporary filesystem with sufficient free space for the production
test doubles. Unknown paths select the representative CPU gate, which
needs the repository's CI dependencies. The quick default runs assist,
overnight, panels and autopilot. A change under `autopilot/lifetime/`
also selects `--suite lifetime`. It discovers the offline study tests
from the repository root. Add an `__init__.py` in each new test
subdirectory so discovery includes it. Run the study's separate replay
command for fresh native trajectories. Additional native or custom tests may
be needed. Failed suites retain the exit code and a short log tail.

After staging reviewed public files, `release prepare` regenerates and
stages only the two manifests. Review the diff and commit separately.
Use `release validate --history --cpu` in a full clone for the history
and CPU gates. Only when publication is authorized, use
`release publish --branch BRANCH --expect FULL_REMOTE_SHA --cpu`
(or `--expect new` for a new branch). This requires a clean checkout,
one origin, successful validation, ancestry, a guarded update and remote
readback. `release verify --branch main --ci --wait 600` also uses the
authenticated GitHub CLI to check the push workflow for the exact revision.

### Incremental privacy checks

Local publication and GitHub Actions use the same checker. A reviewed
commit in `tools/release/privacy_guard.py` records the scope of a successful
full scan. Each run verifies that commit is reachable and checks a digest
covering the scanner, both exception policies, the reviewed manifest and
the entire reviewed set of commit IDs. Missing or mismatched inputs disable
reuse. History checks require a complete checkout without grafts.
In an existing public clone, run `git fetch --prune --tags origin` to remove
stale remote-tracking refs for retired branches such as `codex/inbox`.
Local branches and tags still count toward the history check.

Every tracked working file is read and hashed. The checker verifies the
current manifest independently and rescans changed files and paths with
exceptions. Every commit outside the verified history is checked across
all refs and HEAD, including merge results and files deleted later. The
second check on a pull request still scans the merged working tree.
The report gives total and reused file and commit counts. No private cache,
CI artifact, access token or network lookup is needed to reuse the review.

Run `python3 tools/release/privacy_guard.py --full` for an independent scan
without checkpoint reuse. To renew after a policy change or a long interval,
select an already reviewed commit and set `REVIEWED_COMMIT` in the proposed
checker. From that checkout run the proposed checker against an independent
clean, full clone of the selected commit with
`python3 tools/release/privacy_guard.py --full --root PATH_TO_CLONE`.
The clone must have no other reachable history. Only a passing check of
that precise revision produces a `review_seal`. Review the result, update
`REVIEW_SEAL` in the checker, then compare the incremental and full reports
on the proposed release before publication. Keep the existing review and
publication requirements. The checkpoint never updates itself.

## Earlier verification notes

- The ten selected suites passed locally with 117 tests, 69,629 differential
  births and the offline inheritance and panel audits. The panel verifier
  checked 3,648 histories on 448 keys and all 32 paired contrasts.
- The eight-founder CPU survey beginning at index 7820 retained six early
  extinctions. Both entrants failed on both arms. The audited pairs matched
  the original rows. This checks accounting on an existing example.
- Injecting a one-unit final hash error for archived seed 3950000034
  reproduced the original extinction at tick 830 on the CPU. All 43 fields
  and the entry and end state digests matched the archive.
- The recorded consultation pilot interrupted and resumed an actual CPU
  follow-up. Both expected report hashes matched. The compact view retained
  the contradiction, its single-origin scope and missing token counts.
  The local file exchange used one recorded proposal and no external model.
- Local Git fixtures exercised new branch creation, a fast-forward, stale
  expectations and attempted rollback. The checks used no GPU.
