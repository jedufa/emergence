# Emergence remote research gateway (ERG)

**Architecture proposal · 2026-12-28 · not deployed, not authorized to execute · interface v1 draft**

Goal: let an authorized remote researcher design, submit, observe, recover and
analyze real GPU investigations on an operator-owned workstation without
interactive shell access, without copying private experiment archives to a
public server, and without the researcher's conversation becoming a scheduler.
The operator can leave a bounded experiment running and a different researcher
can reconnect tomorrow. The local scientific Autopilot or human can continue
when the remote agent, tunnel or consultation provider is unavailable.

Companion: [OpenAPI draft](remote_gateway.openapi.json). Its paths, payloads and
limits are proposals, not existing URLs. All example identifiers, hostnames,
profiles and figures in this design are illustrative.
See the [implementation plan](REMOTE_RESEARCH_GATEWAY_IMPLEMENTATION.md)
for the source review and commissioning gates. The [local gateway guide](gateway/README.md)
covers the implemented fixture and stopped-run observation paths.

The [shared CPU/GPU scientific lifecycle](../../../../docs/release/CPU_GPU_RESEARCH_TRACKS.md) governs both adapters as peers, with independent availability and no implicit backend fallback. The local `assist tracks` command now provides a common read-only projection of existing scheduler status; remote submission and GPU consultation remain proposed.

## 1. Baseline inspected and constraints

Emergence main initially inspected at
`3bc2ecadbad4fcc7d4f7d6c46083e259c053763a`; the consultation supervisor
landed during this design at `1eaf2d281c8b85fab9766c756c727266b596fcb1`.
The following design incorporates that implementation rather than assuming
the consultation architecture remains only a proposal.

| Current source | Actual responsibility | Gateway integration |
| --- | --- | --- |
| [Duet Autopilot](README.md) | Offline CPU studies, independent founders, paired fields, timing, removal, recovery, bounded decisions. No GPU dispatch. | Preserve commands; read completed audited evidence. |
| [Journal](reliability/README.md) | Hash-chained decisions, immutable task costs/parents, one local writer, audit without callback execution; interrupted work may repeat. | Use existing journal for study work. Never substitute remote queue counters for journal truth. |
| [Agent consultation design](AGENT_CONSULTATION.md) and [implemented supervisor](consult/README.md) | Optional local CPU supervisor, broker, compiler, evaluator, ledger and compact status. Agent calls off by default. | Extend typed compiler boundary; reuse supervisor, provider profile and fallback. No duplicate research planner; GPU authority remains new. |
| [GPU production](../experience/cuda/production.py) / [controller](../experience/cuda/campaign.py) | Duet vector4 production adapter; immutable plan and ordered verified batch prefix; stop, resume, verify. | First GPU execution adapter; never call native CUDA binaries directly from requests. |
| [Overnight controller](../experience/cuda/overnight/README.md) | Fixed staged, elapsed-budget investigation; its own rehearsal, deadline, reports and child controls. | Register as a separate template later, not nest one competing scheduler inside another. |
| [GPU operator guide](../../../../GPU_AGENT.md) / [operations](../experience/cuda/OPERATIONS.md) | Rehearsal, device identity, batch/thermal/disk guards, GPU-only execution on the GPU host for this science route. | Mandatory gateway admission conditions, no CPU simulation fallback. |
| [EIEL Scheduler](../../../../tools/scheduler/README.md) | Optional engineering-Work/Session assignment and leases; human owns authority; not a science priority engine. | Reuse existing resource/lease and process handshake facilities where applicable; do not reinterpret an engineering assignment as a scientific launch. |
| [Evidence Librarian](../../../../tools/evidence/librarian/cli.py), [storage availability](../../../../engine/campaigns/storage_availability.py), [runtime roots](../../../../docs/release/PUBLIC_SCOPE.md) | Existing evidence and storage authority. Public source does not include private evidence or inherit private qualification. | Use registered custody, storage admission and runtime roots; do not mint qualification, retire evidence, or alter canonical records remotely. |

The CPU Autopilot and GPU experiment are not equivalent engines. Vector4
supports the six-row Duet route on compute capability 7.5, with the tested
K=64 and 2,304 MiB explicit cap. It does not expose all new CPU memory,
mutation, sensory or temporal variants. The full historical replay matched
425,984 rows; this is evidence for that replay, not an unrestricted GPU
capability or future throughput guarantee. The production integration requires
its own 512-row real-device restart rehearsal before new science. Do not
restart prior stopped campaigns. Existing roots keep their own launcher and
revision. No automatic CPU fallback, clock/power changes, new kernel build
flags or code edits through this interface. Local trusted compilation on the
pinned source is part of the production entry point.

The EIEL pressure Autopilot in engine/simulation/autopilot_pkg is a different
simulation mechanism, not the scientific coordinator. Keep these concepts
separate. No changes to reproductive fitness, world semantics or measurement
rules are implied by adding remote control.

## 2. Reuse the owner's existing bridge, not its authority

Review of the separate owner-controlled data/research projects found an
existing outbound reverse SSH tunnel from the workstation to a VPS. The
public HTTPS portal serves static browser assets and forwards selected
machine routes through an authenticated internal POST envelope to a
fixed loopback service on the workstation. The current bounded Workbench
relay checks method/path, request size, response size/type and preserves
status. Its internal hop authenticates independently; it strips/project
fields before public disclosure. Its typed source command uses request IDs,
durable 202 receipts, status polling and 409 for conflicting retries. The
read-only research SQL/API separates public metadata from credentialed
research views; expiring restricted API credentials and bounded results
already exist. Independent client validation checks exact returned identity,
completeness/truncation and content type. These are useful precedents.
The production tunnel, gateway service settings, keys and private archives
were not inspected live. This design deliberately does not publish private
repository names, hostnames, file paths, keys or operational topology details
beyond the generic transport pattern.

Reuse the **transport pattern and existing VPS**, initially as a separate
namespace and isolation boundary; prefer a separately scoped forward/tunnel
endpoint and service account so failure or compromise does not grant access
to other research services. Do not expose the machine's shell, browser,
raw filesystem, SQL service, SSH agent, Git credentials or existing bridge
bearer to remote callers. Do not broaden an existing read-only credential
or unauthenticated source-command route into GPU authority. No data migration
or modifications to the existing data bridge are authorized by this design.

```text
Remote researcher (ChatGPT / CLI / human)
         | TLS, scoped expiring research credential
         v
VPS ERG route allowlist + auth + bounded forwarder
         | existing outbound tunnel pattern, isolated binding
         | independently authenticated internal envelope
         v
Workstation ERG ingress (loopback only)
         | local typed requests, independent policy revalidation
         v
Research supervisor / compiler / durable coordinator
    |            |                         |
    v            v                         v
CPU study      GPU adapter              Consultation broker (optional)
executor       -> production.py         -> configured provider
(if enabled)   -> verified prefix      -> proposal only
    |            |                         |
    +------------+-------------------------+
                 v
        Evidence reader / evaluator / memory
                 |
         Scoped read projections, evidence handles
```

Two planes: control (small JSON, asynchronous operations), evidence (small
typed summaries and bounded content-addressed reads). No raw archives on
the VPS; no persistent scientific results cache there. A relay outage is
a loss of control visibility, not a local execution failure. Ingress must
never wait for compilation/GPU work/agent completion. Prefer existing
in-process relay pattern over a new distributed platform.

## 3. Shared local coordinator and manager boundaries

Extend the implemented consultation supervisor rather than create a parallel
research manager in the HTTP layer. Its existing CPU path must keep working
without a gateway, profile, network or GPU. Do not require consultation to
run a remote GPU plan.

### 3.1 Concrete integration with consult/

- [consult/contract.py](consult/contract.py): existing validate/compile_plan
  handles versioned CPU adviser responses. Factor a registry boundary beside
  that path; register a new GPU panel schema and compiler without weakening
  CPU response validation or accepting unknown templates. Agent proposals
  remain suggestions until locally admitted under an explicit GPU grant.
- [consult/ledger.py](consult/ledger.py): writer(root) locks manager.lock,
  owns manager.sqlite with synchronous FULL; reserve/accept freeze plans,
  allocate keys and write runs transactionally. Preserve all old tables and
  meanings. Its allocation uniqueness is per root, not host-wide. Add the
  shared cross-root allocation authority before GPU submission, and reconcile
  existing root/private inventory; never assume consult's counters alone
  are globally unused. Keep the existing per-root writer and lock.
- [consult/manager.py](consult/manager.py): supervise is a finite CPU loop;
  command/ready/finish/quarantine/audit manage typed nodes, inherit the
  writer lock into CPU subprocesses, prioritize baseline work, charge worker
  slots and continue independent studies after failure. Extend through an
  executor registry and explicit command ingress between scheduling passes;
  never invoke supervise remotely from an HTTP thread or start a second
  writer. Existing status uses a read-only DB connection; no provider call.
  Existing PAUSE/CANCEL/AGENTS_OFF operator markers remain independent.
- [consult/science.py](consult/science.py) and [report.py](consult/report.py):
  CPU-specific observation/evaluation and compact status, plus cursor-based
  events, provide the projection pattern; add GPU readers/metrics rather
  than pretending CPU signatures exist in vector4 results.
- [consult/adviser.py](consult/adviser.py) / [broker.py](consult/broker.py):
  use the existing optional local model, signed-in Codex and private file
  exchange; profile chosen locally per invocation, no paid/automatic provider
  fallback. File bridge already supports request/response atomics, but is
  not itself a GPU transport or proof of cloud tool connectivity. Do not
  enable AGY argument exposure. Agent unavailability does not block GPU jobs.

The reported [pilot](consult/PILOT.md) completed an additional CPU
comparison with a contradictory outcome from one founder and an outage
run where both planned CPU campaigns finished. The recorded raw inputs
370,030 bytes versus 29,497 bytes of queued dossiers are about 92% smaller
in bytes, not a measured token or GPU benefit. Signed-in Codex and installed
local-model operation were not exercised in that pilot. Preserve those
limits and use the same style of real end-to-end remote GPU demonstration.

### 3.2 Ownership and coordinator boundary

| Manager / adapter | Owns | Interface |
| --- | --- | --- |
| Remote ingress + access | authentication, request validation, scoped projection, request correlation | submit/read/status/control by typed IDs; no executable construction |
| Capability registry | installed, pinned templates, schemas, engine/analysis fingerprints, supported limits, availability | describe(template), validate(params), estimate(params) |
| Research manager / plan compiler | scientific question, locked hypothesis/control/analysis, graph, seed/field reservation, approval | preflight(proposal), accept(frozen_plan, owner_grant), follow_up(verified_outcome) |
| Coordination & resources | durable idempotency, admitted queue, generation leases, actual resource admission against existing guards | claim, reconcile, heartbeat, reserve, settle, hold |
| GPU execution adapter | trusted argument builder, dedicated run root, foreground worker group, saved native outputs | launch, inspect, request_stop, audit, recover |
| Evidence/evaluation | immutable receipts, selected fields, verified summaries, claim history, export policy | snapshot, compare, analysis, evidence_handle, events |
| Consultation broker | optional provider attempts and proposal validation | existing request/response/generation protocol; never launch itself |

One host-wide remote admission coordinator, one writer for its gateway
commands/grants/leases/export transitions, and one existing consult writer
per scientific root. This is a small operational ledger, not a duplicate
science database: it stores opaque root/job mappings, principal/command
receipts, global allocations and quota reservations, worker ownership and
projection snapshot references. The consult ledger retains the authoritative
scientific questions, plans, runs, spend, evidence, claims, consultations
and local events. GPU's immutable plan/chunks/receipts remain native authority.
V1 may run an independent fixed GPU plan from the trusted gateway executor
while offline CPU studies use consult unchanged; the research manager imports
its verified snapshot through a typed local result/receipt adapter (not a
raw DB write). To support one's Autopilot submitting GPU follow-ups, introduce
a shared compiler/admission call or durable typed local command inbox
consumed by the same gateway coordinator. Both local Autopilot and remote
researcher submit through that one admission boundary. No cross-database
atomicity assumption: use durable handoff/outbox IDs, idempotent imports,
reconciliation and native receipt hashes. Never allow the relay to edit
manager.sqlite or native journals. Preserve existing per-root semantics,
explicit format versioning and ordinary offline execution. Store runtime
data outside source, on operator-approved local durable filesystems; existing
root resolver and storage guards apply.

Do not assume local and gateway workers coordinate automatically. Per-root
flock only prevents two processes using one campaign root. Require a host-wide
GPU UUID lease shared with all enabled science routes and existing resource
manager where available; if manual/legacy jobs cannot honor that lease,
reserve a dedicated GPU window and check active GPU processes before
admission and at launch. Unknown ownership => HOLD, not steal or kill.
Start with one GPU campaign at a time (the native controller may batch
thousands of worlds internally); serial per GPU, concurrent approved
analysis if it does not starve it. Account for other projects' CPU, RAM,
VRAM, disk, thermal and operator work. Gateway never changes priority or
kills unrelated processes.

## 4. What remote researchers can do

Expose GET status/capabilities, search jobs, inspect a job's committed
progress, results, compact comparisons, events, and evidence by opaque handle.
Expose POST preflight, commit a frozen plan, cooperative control, and
allowlisted asynchronous analysis. Separate scientific jobs, analysis jobs
and consultation attempts. Never make a general "execute" or SQL endpoint.

### 4.1 Template catalogue and scientific proposal

Initial candidate templates (not advertised executable until their adapter
and preflight were exercised):

- `duet.vector4.panel.v1`: first GPU target, compiler produces the native
  seven-column ASCII plan (seed, mode, law, intervention, field, prefix, ticks)
  in fixed order. Native seed and field unsigned 32-bit; modes 0 blank,
  1 copy, 2 fresh signs; laws 0 intact, 1 rare, 2 independent rows, 3 block,
  4 inactive-only; interventions 0 intact, 1 all marks, 2 third row, 3 other
  marks, 4 substitute the second reading for the third. Development 1..57600
  and challenge 1..14400, constant within a plan. API labels are indices
  in this exact contract, not universal policy parameters.
- Existing CPU templates `survey.v1` and `mechanism.v1` retain the
  Agent Consultation semantics and audits. Enable only on a designated CPU
  host/profile; do not run CPU simulations on a GPU-only host.
- Future `duet.vector4.overnight.v1` wraps the approved overnight controller
  with fixed plan, saved elapsed deadline, stage report and child audit. No
  additional adaptive scheduler or runtime law changes.
- Future independent adapters for new engine/mutation/pressure/routing
  capabilities. A request for an unsupported mechanism creates a capability
  backlog suggestion, not permission to patch kernels, run experimental code,
  or remap a different metric.

A GPU panel proposal includes question, hypothesis, alternative, prediction,
falsifier, design role (exploratory/replication), pinned template and engine
fingerprint, origin and field counts, matched arms, development/challenge
horizons, analysis ID, resource ceiling, and optional source question or prior
audited job. The compiler allocates fresh keys from a durable disjoint ledger
including local **private** historical assignments; if completeness cannot be
established, refuse fresh-founder claims/admission. For paired designs every
origin gets every planned arm on the same relevant field. Define control arm
and grouping unit explicitly; freeze exclusions and analysis before running.
Holdout cohorts and seed allocations are access-scoped; remote clients may
refer to an opaque allocation, not read hidden outcomes. Results count
worlds/rows, independent founders, paired informative controls and early
extinctions separately. Exploratory selection does not confer confirmation.

Preflight checks template schema, closed enum values, required controls,
source/engine, capacity and privacy; reports predicted maximum logical
world-ticks (rows x sum of horizons), physical tick upper bound for
successful scientific work excluding retry/startup, worst-case disk,
wall time budget/admission holds, approved analysis and grant requirements.
Actual utilization is separate from estimate. Final preflight persists an
immutable resolved plan and reserves tentative seed/field allocations with TTL;
release unused allocations on expiry only if no run or exposed outcome was
associated; prefer never recycle allocated identifiers to avoid ambiguity.
No live GPU or private archive scan on the HTTP thread. Consult the local
allocation index, and reject if index freshness is unknown. A local
preparation command may refresh the index under owner policy.

Submit echoes plan ID and digest and an owner-approved grant. Recheck
revision/registry, allocations, quota, storage, hardware, current grant,
plan expiry and rehearsal before spawn. If conditions change, hold/refuse;
never silently shrink science, change seeds, switch engine or shorten
horizons. Keep the approved plan in original native format. New parameters,
source or analysis require new immutable plan and fresh root. A branch from
another experiment is a new plan with parent evidence. Existing vector4
boundary frames are diagnostic output, not resumable mid-world checkpoints:
initial API supports matched fresh replays and batch-level resume only.
Checkpoint branching is advertised only by future tested adapters with
compatible checkpoint/state/RNG identities.

### 4.2 Remote control and status

Status separates authoritative committed progress from observed heartbeat and
estimated work. Expose job state, reason, generation, source and plan digest,
assigned and committed rows, in-flight estimate (not counted), logical and
physical successful ticks, attempted compute/wall time including startup,
failures, retries, disk usage, last verified receipt, last heartbeat, ETA
and its methodology or null. No PID, raw local path, hardware serial or
private environment. A job may be active with a long interval since the
native status changed, so coordinator heartbeat is separate. A reachable
VPS page is not evidence the workstation is online.

```text
preflight -> plan (not execution) -> accepted/queued -> checking
-> running -> draining -> auditing -> completed
                     |-> paused -> queued/resume same plan
                     |-> failed or quarantined (preserve evidence)
                     |-> interrupted -> reconcile -> paused/queued
queued/checking/running -> cancel_requested -> cancelled (preserve)
queued/checking -> held (reason) -> eligible only after checks
```

Control is revision-fenced: pause drains current native batch and stops
new ones (may wait through startup controls); resume only the same frozen
plan, still-authorized budget and same root/device; cancel is terminal
for further automatic scheduling and preserves verified prefix. No
remote deletion. Cancellation is cooperative first, then an operator-set
bounded deadline and owned-process supervision if necessary; preserve
incomplete attempt diagnostics, never publish unvalidated output. Native
CUDA invocation/batch limits are currently one/two hours; advertise
possible pause latency rather than claiming instant checkpoint. Select
smaller max-width before launch where experiments need responsiveness;
a safe same-plan width change on allocation/timing failure follows the
native contract and audited operator policy, not changed science. The
operator's emergency STOP/disable always wins and is local, independent
of connectivity. Subsequent resume requires fresh operator clearance.
V1 local stop admission vs stop active semantics must be explicit:
disable new launches by default; separate local emergency stop drains
or terminates after configured safety deadline. Expired/revoked client
credentials stop further requests; an already accepted local bounded
job continues under its separate owner grant unless that grant/STOP
requires draining. Grant expiry also bars new batches at the defined
safe boundary. The existing production controller does not implement a
remote grant/lease admission hook: add a small trusted pre-dispatch guard
at its batch boundary (or a controller-owned equivalent with demonstrated
race-free semantics) before enabling this guarantee. An external polling
watchdog alone is not sufficient. Do not fork native simulation semantics.

### 4.3 Execution adapter contract

Implement methods `probe(spec)`, `prepare(plan)`, `start(plan, lease)`,
`inspect(run_id)`, `request_stop(run_id)`, `audit(run_id)`,
`recover(run_id)`, `export_snapshot(run_id, receipt)`. Only local trusted
registry may build argument arrays, worktree/device/root. Caller does not
supply command, path, raw plan text, arbitrary flags, environment, URLs,
shell snippets, binary, code patch, credentials or provider. Initial worker
supervisor starts pinned production.py foreground under an owned process
group/unit, rather than double-detaching. Before first launch run the
existing production 512-row rehearsal in an idle leased GPU window, using
its own root and deadline. Admission verifies rehearsal digest, engine,
runner, device profile and recorded PASS; rerun when route/hardware changes.

Initial native mapping:
- Generate planned ASCII file deterministically; bind its SHA-256, full
  source/runner fingerprints, engine and analysis version, seed/field
  allocation and resource/grant snapshot.
- Local adapter invokes production.py with compiler-chosen --plan,
  --root, --device, --max-width. Use --status for native lock-derived
  status; --stop for graceful drain; --verify only in a stopped root.
  Preserve GPU temperature/free-memory, thermal cooldown, timeout and
  disk guards. Require existing checks at every native launch. Do not
  set an arbitrary lowered reserve or bypass hardware checks.
- Read only immutable, completely published chunks/receipts under the
  native protocol, validating their order, digests and case assignments.
  A live snapshot is labelled provisional until terminal --verify.
  Never infer resume cursor from status.json. Missing/corrupt or
  divergent files cause quarantine and explicit engineering incident.
- Completion requires all assigned rows and successful native verify plus
  evaluator validation. Paused/cancelled/failed prefixes may have a
  separately verified partial snapshot, never a completed result claim.
  For active jobs read published prefix without opening native write lock
  or full verification; run stopped-root audit before science use for
  follow-ups. No arbitrary CPU replay on GPU-only host.

Resource admission must reserve worst-case bounded storage incl. staging,
failed work/logs and export, CPU/RAM, GPU lane and wall-time; use existing
storage contract and native guards, the stricter wins. Never reclaim
data automatically. The native GPU cap/temperature safeguards are
not a substitute for shared host admission. Daily rolling limits include
failed attempts and retries; if physical ticks of failed work cannot be
reconstructed, report unknown with conservative reserved upper bound and
charge measured GPU seconds. No budget replenishment from repeated requests.

## 5. API and client interface

See [OpenAPI](remote_gateway.openapi.json) for v1 wire types. Paths are
relative to configured HTTPS /emergence/api/v1 mount; no secrets in URLs.
Use UTF-8 bounded JSON, opaque IDs, UTC RFC3339 timestamps, integer counts,
SHA-256 strings, explicit unknown/null, schema version. Reject unknown
request fields, duplicate keys, nonfinite numbers, unrecognized query keys,
nested/excessive inputs and invalid UTF-8. Canonicalization for digest:
UTF-8 JSON with sorted object keys, compact separators, no NaN, exact
integer values and fixed schema-defined fields; hash frozen canonical bytes.
Record version and exact digest, do not hash a lossy display projection.
Use stable errors with code, safe message, request_id, retryable and
resource revision if relevant. All request/response semantics are
implemented server side, not dependent on client validation.

| Operation | Purpose / essential result |
| --- | --- |
| GET /status | workstation heartbeat, capabilities revision, policy/lease state, aggregate resources, queue, freshness |
| GET /capabilities | enabled vs unsupported templates, engine digests, controls/params, analysis IDs and limits; no secrets |
| POST /plans/preflight | enqueue bounded proposal validation and plan freeze; return a durable command receipt, with plan_id in command lookup after settlement |
| GET /plans/{id} | retrieve scoped frozen-plan descriptor, exact digest and decision/expiry |
| POST /jobs | admit plan by ID+digest+grant; 202 durable job reference; no code execution on request thread |
| GET /jobs | reconnect using owner-scoped cursor, state filter, bounded limit |
| GET /jobs/{id} | status, revision, counts, timing, holds, provenance |
| POST /jobs/{id}/controls | pause/resume/cancel, expected_revision; command receipt and job reference |
| GET /jobs/{id}/summary | compact snapshot, evidence denom/controls/conflicts, audit state, missingness and handles |
| GET /jobs/{id}/artifacts | paged allowed manifests and digest/bytes, no local path |
| GET /artifacts/{id} | metadata only, export scope, exact digest, source receipt, transfer limits |
| GET /artifacts/{id}/chunks | bounded bytes by offset/length, Base64 and chunk SHA-256, exact immutable artifact digest and next_offset |
| POST /analyses | validated analysis ID, input job/snapshot+hash, parameters and grant; async job receipt |
| GET /events | ordered per-scope cursor; optional job filter, stable watermark, pagination, status/observations/event ids |
| GET /commands/{id} | original command and current settlement/status; lookup lost-reply outcome |

Authentication required everywhere (optional separate non-sensitive health
route not part of v1). Expected status: 200 read, 202 committed
command receipt, 400 malformed, 401 missing/expired authentication, 403
scope/grant violation, 404 unknown/not visible, 409 conflicting replay,
revision/plan mismatch or invalid state; 410 expired cursor/plan/export,
413 size, 422 unsupported template/parameters or invalid design,
429 rate/budget throttle with Retry-After, 503 workstation unavailable/hold
that prevents admission. A scientifically valid result can be negative;
completed is not evidence of an effect. Typed holds on admitted jobs do
not become anonymous HTTP failures.

Every POST has a client-generated request_id in body. Unique by principal
+ operation + request_id, bind canonical body and resource ID. Exact retry
returns original receipt, including job/command ID, even if queue full;
changed payload returns 409. Authenticate and authorize replay before
returning. If link drops after 202 not seen, retry identical bytes and ID
or inspect by receipt; never invent a second ID to retry. Atomically
persist receipt, plan/job state, reservations and event before returning
success. No new job on repeated requests; physical work may repeat after
a crash, so account separately. Return command state from command lookup;
202 is acceptance, not proof it started or succeeded. Recheck control
expected_revision before admission and apply with state fence; on conflict
read new state and make a deliberate new decision.

GET event cursor is an opaque scoped token for a monotonically increasing
committed event number, bound to filters; page until has_more=false. Event
entries carry event_id, job_id, attempt generation, type, timestamp and
small payload. When cursor expires due to bounded retention, return 410
with instruction to re-list jobs/read latest snapshot and start a fresh
cursor. Polling, not SSE/WebSocket, is enough for v1. Target polling 15s
active and 60s idle; use backoff+jitter/Retry-After for busy/offline. Do
not retain locks while waiting. A long-running agent can ask for deltas
within a turn; future conversations reconnect with job/plan IDs and last
cursor. No assumption of continuous ChatGPT background polling.

### Remote researcher tool surface

Transport-independent tool types should be generated/wrapped from the
OpenAPI contract with short descriptions: research_status, list_capabilities,
preflight_experiment, get_plan, submit_experiment, list_jobs, get_job,
control_job, get_summary, list_artifacts, get_artifact, read_artifact_chunk,
run_analysis, poll_events, get_command. Group read tools where helpful,
but keep mutation and read permissions distinct. Return small structured
JSON, not HTML or raw stdout. Provide a locally installed CLI wrapping
the exact same API for operator/Codex (config file permissions, no tokens
in argv, logs or prompts). Tool caller selects approved template,
parameters and plan ID, not arbitrary URLs.

For ChatGPT, prefer an explicitly connected remote-tool integration (for
example a compatible remote MCP server or custom action, only if available
to the chosen client and approved by the owner). MCP/action is a thin
translator; policy and execution remain on the host. A tool integration
must support authentication, POST, response sizes, errors and binary
chunk decoding. Do not assume ChatGPT's present web search, browser or
sandbox can perform authenticated calls or download private files:
network access is session-dependent. Commission in the actual target
ChatGPT session with a read-only health/capability probe, then one
owner-authorized test command through the same path. A signed-in local
Codex process is not proof of cloud ChatGPT connectivity. If direct
connection is not supported, use the same local CLI with manual transfer
of approved summary/plan/receipt, or the optional consultation broker
on the workstation with structured request/response. No public GitHub
mailbox, credential pasted into conversation, generic proxy or policy
workaround. The scientific job does not depend on remote connectivity.

## 6. Evidence interface: research, not a file browser

Use producer-owned immutable snapshots for summaries, pages and artifact
manifests, bound to plan/source and native receipt hashes. Store full
raw evidence locally. Native 64-bit entry/final fingerprints are
comparison aids, not cryptographic evidence integrity. Each exported
artifact gets a stable opaque ID, media type, byte count, SHA-256,
owning job, snapshot, source receipt, authorization class and expiry.
Never accept filesystem paths. Open exact regular files beneath fixed
roots with race-resistant no-symlink traversal, then verify identity,
hash and export approval. Do not serve arbitrary ZIPs/logs or path
patterns. Filter holdout/restricted evidence at producer with allowlisted
fields. Validate each chunk offset/length and immutable digest; use
bounded Base64 chunks over existing JSON relay (initial 128 KiB decoded,
1 MiB decoded envelope limit), client reassembles and checks final
byte count and SHA-256. Avoid returning large raw data to model context;
only request selected evidence, not entire archives. Expired grants
are checked per chunk; no bearer in signed URLs. Direct larger private
transfer is a future opt-in implementation, not a v1 fallback.

Default summary <= 32 KiB, target 2–4k tokens for most decisions.
Includes status, source/plan/snapshot, audit classification, founder
and row denominator, extinct/noninformative/missing counts, per-arm
aggregate, paired effect + uncertainty method where applicable,
controls/falsifier results, contradictions, cases worth inspecting
and evidence IDs. Show null for unmeasured; no generated claim without
native evidence. Details and methods versioned. Initial analysis
`duet.matched_survival.v1`: complete paired cohorts, final-active
and challenge-survival definitions explicitly registered; paired binary
survival difference and informative controls; report effect size,
counts, exclusions, uncertainty only if estimator and sample design
support it, early extinction denominator retained; no post-hoc
confirmatory p-values. No inference from width alone. A second analysis
`duet.tick_accounting.v1` reconciles receipt row counts, logical/physical
ticks and active-batch time vs end-to-end wall/failed work. Results bind
input snapshot and analysis code hash; analysis never alters inputs.
Unregistered analysis requests become proposed capability work.

Results may be inspected during long campaigns, but a live provisional
prefix must not trigger confirmatory claims or adaptive changes to the
frozen plan. Adaptive follow-ups use a new separately preregistered
plan, verified parents, disjoint fresh replication keys and budget.
Maintain random-exploration reserve from consultation design (initial
20% as a local campaign policy, not a remote override). Freeze
prediction, alternative, falsifier and analysis before unseen outcomes.

## 7. Durable recovery, budgets and operation

1. Local gateway coordinator inserts immutable plan/command/reservation event
   in one transaction (SQLite with synchronous FULL; WAL only after tested
   durability on the local filesystem). It must not change existing consult
   DB mode or format silently.
   Job state, request IDs, exact source and budgets survive client/VPS
   restart. Use stable time sources (UTC for audit, monotonic during
   attempts); wall-budget deadline persists through reboot.
2. Before spawning persist attempt generation and reserved root, obtain GPU
   lease, revalidate grant and local guards; use a documented ACK-gated
   process-start handshake analogous to the optional EIEL Scheduler. Do
   not reuse its engineering authority or claim science qualification.
   Record owned process and start identity before allowing work.
3. Heartbeat coordinator/attempt every 15s, consider stale after 90s
   (initial tuning). Renew only the current generation. Process may be
   alive or lost: reconcile root lock, owned process identity, lease,
   saved manifest and native prefix, not stale PID alone. Never launch
   concurrent same-root or same-GPU work. Fencing requires actual exclusion
   or verified process termination, not a DB revision only.
4. On service restart adopt an owned live worker if identities match;
   otherwise keep held until safe to reconcile. On confirmed loss,
   account interrupted work, inspect native verify and resume same plan
   only if grant/deadline/attempts allow. Never repair corrupt/audit-failed
   data automatically; quarantine. Preserve failure files and logs.
5. Native completion -> stopped-root audit -> atomic snapshot publication ->
   settle costs/release leases -> event. Reconcile crash between native
   commit and DB confirmation by exact receipt hash; do not duplicate
   scientific results. Final artifact handle only after file verified and
   referenced in DB. Use native receipt as truth; bounded status snapshot
   can be rebuilt.
6. On tunnel failure, VPS sends explicit 503/stale; no VPS command spool
   that could replay unexpected writes. Local jobs and ordinary Autopilot
   continue. Reconnect by retry ID/job/event cursor. On unavailable
   consultation provider keep ordinary deterministic studies and independent
   GPU work running; queue/defer optional questions per consultation design.
   Never fall back to paid APIs or a different permission profile.

**Proposed conservative initial limits** (operator-selectable, not actual
host quotas): one GPU job; 20 queued; first smoke <=512 rows/rehearsal
separate, one bounded real panel <=8192 assigned rows or smaller negotiated
grant; 30 new commands/minute per principal; 60 reads/minute; 64 KiB
request; response max 1 MiB; summary <=32 KiB; pages default 25 max 100;
chunk <=128 KiB; one active export/read worker per principal initially;
two retries max for explicitly recoverable interruption, no automatic
retry on parity/corruption or revoked grant. Owner sets total GPU-hours,
disk reserve, bytes, max logical ticks, elapsed overall deadline and
allowed template/device profile per grant; refuse missing/unknown limits.
Preserve existing native guards and local storage reserve (whichever is
stricter). Larger scientific workloads need explicit capacity approval,
not more requests to circumvent budget. Target normal read p95 <2s and
command durable ACK p95 <3s excluding offline state; measure on actual
tunnel. No busy waits or polling floods. Measure gateway overhead,
native work and elapsed end-to-end separately.

## 8. Security, operations and failure matrix

Two distinct credential classes: remote principal (short-lived, scoped to
project/allowed jobs, read/submit/control/analysis/export scopes) and
internal relay (separate service credential, only fixed workstation
endpoint, no user-accessible token). Owner creates grants locally, with
template allowlist, source and device profile, per-job and cumulative
budgets, expiration, scopes and revocation. Remote client cannot mint or
change grants. Admission/replay/reads independently check current
principal and grants; use TLS with validated certificates, private
credential files or client secret storage, no bearer in URL, browser JS,
model context, repo or errors. Forward only validated method, path,
query, body, request correlation and trusted authenticated principal
assertion; bind it cryptographically to method/path/body digest and
expiration/nonce, validate locally. Do not pass client Authorization,
Cookie, Host, or arbitrary headers to another service. Exact retries
may receive freshly authenticated internal envelope, same command bytes.
Use separate audience/keys, replay protection, least privilege and
rotatable credentials. A generic Origin check is not authentication.
No cross-origin browser mutation; no public science data routes. Rate
limit both hops, body length before decode, reject malformed encodings,
transfer-encoding ambiguity, path traversal/encoded paths/absolute URLs,
redirects, unbounded decompression. No arbitrary upstream target.
Restrict loopback listener/Unix socket owner and service identity; no
inbound port on home router. VPS access logs contain correlation/status
only; no request payload/token. Owner-local audit records principal,
grant, command ID, digests, decision, resource use, stop and export;
redact private paths and serials from remote projection.

| Failure | Required behavior |
| --- | --- |
| Lost request reply / duplicate submit | Retry same ID, one durable accepted job. |
| Conflicting ID / stale revision | 409; no state mutation, reread. |
| Bridge/VPS down | Local bounded jobs continue; remote 503/unknown, not fake progress. |
| Auth expires / grant revoked | Reject reads/writes; no further launches for revoked/expired job grant; drain at boundary per policy. |
| Manual GPU busy / lease uncertain | Hold, never kill unrelated process or bypass GPU lock. |
| Low disk, high temperature, CUDA OOM | Native + host guards; bounded allocation retry only as supported; hold or fail safely. |
| Worker/service/PC crash | Reconcile same root and committed prefix, verify before retry; no stale writer. |
| Source changed or case mismatch | Refuse resume; preserve old run. |
| Corrupt receipt / audit / parity fails | Quarantine scope; no science classification; continue unrelated work if safe. |
| Missing artifact access / truncated page | Explicit missing/expired/truncated metadata; no inference. |
| Unsupported experiment | Structured rejection / capability suggestion, never run new shell or flags. |
| Agent consultation fails | Continue deterministic plan; no required AI fallback. |

Deploy only on explicit owner authorization: versioned immutable service
install/rollback, local owner config outside Git, service account, separate
endpoint, health checks and explicit local remote-disable. A rollback must
not roll back durable job ledger or evidence; freeze new admissions if
schema compatibility unknown. No cloud dependency for existing offline
commands. No changes to existing data services beyond approved route
integration, test their regression unchanged. Never publish operational
private details in this public source repository.

## 9. Representative research workflow

Example (illustrative, not a commissioned experiment):

1. Remote researcher reads capabilities, status and recent audited summary
   in a few small calls. Sees an unresolved copy-vs-fresh-sign mechanism
   on a matched food field. Asks for a panel of 32 independent founders,
   one field each, three arms (blank/copy/fresh signs, intact challenge).
   Register hypothesis, rival, falsifier and analysis. 32 x 1 x 3 = 96
   assigned rows; at 57600 + 14400 ticks maximum 6,912,000 logical
   world-ticks. Shared histories and extinction may reduce actual work;
   no performance promise.
2. Preflight resolves keys, fixed analysis and exact source, returns
   cost/holds and digest. Owner's scoped local grant covers this panel.
   Submit returns durable job ID immediately; native executor performs
   required checks and simulation. Agent continues unrelated CPU work
   elsewhere; no new CPU simulation on GPU-only machine.
3. Poll status/events periodically; summary identifies committed batches,
   then completed audit and paired counts (including dead/uninformative
   controls). Retrieve only relevant manifest/chunks by handle.
4. Read a completed snapshot in a fresh conversation, request allowed
   analysis, compare predictions and observed effects. A negative result
   is retained. A surviving effect prompts a separately preregistered
   replication plan with fresh founders or field comparison, not silently
   edited original plan. Optional Autopilot consultation can propose
   that plan; compiler and grant remain identical authority gates.

This replaces manual send-plan -> launch -> copy archive -> upload -> read
with plan -> receipt -> compact summary -> new question. It does not
remove scientific reasoning, controls or evidence custody.

## 10. Implementation and acceptance sequence (usage before qualification)

**P0 — access and inventory, no launch.** Inspect deployment-specific Autopilot supervisor/consultation state and
verify the newly implemented consult integration, existing live relay configuration and
credential scopes with owner-local access; decide shared or dedicated
tunnel endpoint; reconcile resource manager and all GPU consumers, private
allocation inventory and active/stopped roots. Select accessible ChatGPT
tool mechanism. Confirm read-only actual target session probe without
giving existing data-door credentials extra authority. Do not touch
existing deployment. Deliver inventory, explicit threat model, local
operator policy and test plan.

**P1 — interfaces and fixtures.** Implement schema validators, local
registry/compiler/command store, fake executor and restart reconciliation.
Test every endpoint including authorization on artifact chunks, request
replay at capacity, conflicting request, revocation between ACK and
spawn, stale revision, lease expiry, out-of-order receipts, corrupt
manifest, cancellation, private path traversal, request floods,
oversized payload, holdout leak and broker unavailable. Inject process
kills at each transaction/publish boundary. Validate OpenAPI examples
and local CLI. Require zero unauthorized executions, zero duplicate
logical jobs, no lost accepted command or evidence, reproducible
plan digest and exactly preserved existing CPU/GPU paths.

**P2 — real read-only observation.** Install a local-only gateway and
read an approved existing stopped experiment without changing it:
independently compare native --verify, source, every projected count
and evidence digest; compare compact summary to local analysis; validate
read-only credentials and attempted write denial. Rehearse relay in
isolated service with fixture; verify unaffected existing bridge routes.
Observe online, disconnect, stale and reconnect. Verify actual ChatGPT
tool/API access and scoped read/export; if unavailable stop remote
commissioning, preserve local CLI.

**P3 — one real end-to-end bounded launch.** With explicit owner approval
and idle GPU, complete vector4 rehearsal on real hardware. Submit one
96-row (or smaller agreed) new, scientifically meaningful matched panel
from the actual remote client with a locally minted bounded grant.
Deliberately drain at first complete batch and restart same root;
disconnect tunnel midrun, reconnect with same ID/cursor, verify no
extra accepted job and exact assigned cases. Final native audit and
independent reference comparison of result digests; preserve negative
results. Test owner STOP and expired grant without disturbing other
jobs. Retrieve an immutable result summary and selected artifact in
fresh chat; verify bytes/hashes. No hardware run is authorized merely
by publishing this document.

**P4 — actual research loop.** Perform at least one multi-stage new
scientific question -> audited campaign -> new follow-up -> audited
comparison, with optional consultation both enabled (approved provider)
and disabled/unavailable. Measure on matched workloads against manual
handoff and direct CPU Autopilot where applicable. Log time to launch,
time to verified insight, GPU utilization/physical/logical ticks,
overhead and idle time, total transfer bytes, input/output token
counts incl. retries (unknown if unobservable), useful resolved
questions per compute hour, controls missed, errors and manual
interventions. Initial targets: >=50% reduction in median agent input
tokens vs full raw review, <=5% overhead on sustained GPU execution
vs same native workload, zero lost/duplicated accepted rows, all
prespecified critical controls visible; report actual results and
uncertainty, not promises. At least one real disconnected/restarted
campaign and fresh-session retrieval. Do not optimize throughput at
expense of scientific evidence.

**P5 — expand authority only after use.** Large/overnight plans,
additional engine adapters, checkpoint branching, registered analysis,
optional broker/MCP enhancements, multi-GPU and richer research memory
only after realistic end-to-end usage demonstrates utility. Then
QualPrep/qualification for the exact route, source, schema and
environment as appropriate. Do not grant QRR status based on mocks,
relay availability or an old GPU benchmark.

Success is a scientist using the gateway to obtain a real verified
result and an improved next experiment while the operator is away,
with bounded cost, no secret exposure, no duplicate execution authority
and complete reproducible custody. A working endpoint alone is not success.
