# Duet remote research gateway implementation plan

**Reviewed baseline** · Public `main` at `225825fa3934dab151196f06d9edb23856ddf8df`

**Decision** · Ready for a local fixture implementation. Real GPU admission
requires the execution, lifecycle, allocation and fencing checks below.
This review covers the source and [wire draft](remote_gateway.openapi.json).
The [architecture proposal](REMOTE_RESEARCH_GATEWAY.md) describes the eventual
research workflow and commissioning sequence.

## Findings and implementation decisions

| Priority | Observed seam | Decision for implementation |
| --- | --- | --- |
| Blocks GPU admission | The draft calls `production.py` as a foreground worker. Its [campaign loop](../experience/cuda/campaign.py) owns a per-root lock, checks source and free disk, and publishes atomic batches. The public branch lacks the required canonical lifecycle, release-default and CRCA commit ancestry. The [public source boundary](../../../../docs/release/PUBLIC_SCOPE.md) excludes private custody and qualification state. | Integrate the required commit ancestry in the execution worktree. Prove a registered Duet adapter can bind the existing vector4 route through compile, preflight and Launchpad, preserve native restart identity and seal exact inventory. Keep the public fixture package independent. Validate the integration diff against the public source boundary before any public publication. |
| Blocks GPU admission | [Production](../experience/cuda/production.py) runs CUDA startup controls via `prepare`; one logical batch can invoke several CUDA subprocesses after OOM. The outer loop checks STOP between logical batches. A per-root lock and sampled device usage leave host-wide admission unresolved. | Gate startup controls and every native invocation, including allocation retries. Serialize permit consumption with revocation and deadline checks. Hold the GPU UUID lease and exclusion through actual worker/child exit. An already authorized invocation can drain within its reserved envelope. A busy or ambiguous device is held. |
| Blocks fresh-founder claims | [Assist research](../../../../tools/assist/research.py) checks public inventories, one registry and an optional supplied reservation file. [Consult ledger](consult/ledger.py) reserves keys inside one scientific root. Both can run independently. | Qualify the completeness of a local allocation index across enabled producers and prior private assignments, or prove an exclusive unused namespace and enforce it against every enabled writer. Allocate in the same transaction that freezes the plan. Fail closed when coverage is unknown. Burn allocated keys on expiry. |
| Blocks finalization | The draft expects raw evidence and failure diagnostics to stay available locally. [Current retention policy](../../../../governance/EIEL_Run_Artifact_Lifecycle_Runbook.md#current-default-report-only-finalized-runs) retains a single self-contained Markdown report by default. | Keep native artifacts while running, recoverable, or under a valid hold. At terminal closeout verify the native result and report, release only via the lifecycle authority, and expose approved report content or derived projections. Artifact handles to retired material expire. A paused or retryable interrupted root stays protected. |
| Resolve in P1 | The draft requires synchronous durable plan preflight while also ruling out compilers and private scans on the request thread. The API allows multiple fields per founder, but Assist compiles and pairs exactly one field per founder. | Queue preflight as a durable command and publish the frozen plan asynchronously. Limit the first GPU schema to `fields_per_founder=1`. Reuse the matched-design and analysis primitives behind compatible local interfaces. |
| Resolve in P1 | Native `--status` and [Assist watch](../../../../tools/assist/diagnose.py) report observational state. Stopped-root `--verify` replays committed chunks and returns a summary even for a valid partial prefix. | Project progress only from complete atomically published batches. A verified partial prefix has its own status. Require full assigned coverage, source and digest identity, native verification and evaluator checks to publish a completed result. |

The lifecycle and CRCA anchors for an execution target are
`3387870cef323dfd2c32081ec54670cab490b4b8`,
`522f8caa61c0b09308bdc2c6bc70428d9855051e` and
`86477bdcd0702ddae3bfd27597bf2007dbd127a0`. Verify ancestry first,
then verify behavior through the normal front door. Source files copied into
the public snapshot give useful implementation references. The public branch
currently carries a separate product history and lacks the private repository
markers and Librarian catalog needed for a ready Workspace receipt.

## P1 · Local fixtures and contract freeze

Build under `examples/research/duet/autopilot/gateway/`, with a local CLI
and an injected fake executor. Enable only synthetic capabilities. Keep
the consult supervisor's existing CPU commands and SQLite schema intact.
End the first slice at a CLI round trip from preflight command to completed
fixture summary, including restart after a lost reply. Add the HTTP
adapter after this state machine works through the local interface.

1. **Wire contract and compiler.** Make `POST /plans/preflight` return
   a durable `202` command receipt. Extend command lookup to return the
   resolved plan ID on success or a typed rejection. Test lost replies
   using the original request ID. Use the same model for submit, control
   and analysis. Rename or explicitly define wire byte caps so the Base64
   envelope fits the relay limit, and test the encoded response cap.
   Document `WWW-Authenticate` on 401 and the existing `Retry-After` on
   429/503. Keep bearer scope checks on the host. Align OpenAPI, examples,
   CLI and server tests before generating connected tools.
   [OpenAPI 3.1](https://spec.openapis.org/oas/v3.1.1.html)
   [Bearer usage](https://www.rfc-editor.org/rfc/rfc6750.html#section-3)
2. **Frozen plans and costing.** Validate UTF-8, strict JSON and exact types
   before evaluating the design and multiplying row bounds. Require a named
   control, distinct arm tuples, uniform horizons, registered analysis and
   explicit matched contrasts. Resolve founder and field IDs locally, then
   reuse Assist's plan emission and the [native parser](../experience/cuda/backend.py)
   as the final byte-level check. Bind schema version, exact source/engine and
   analysis identities, native plan digest, allocation and hard budgets in the
   immutable plan. Keep current holds and status outside the digest. Include
   golden cases for non-ASCII text, reordered JSON keys and native row order.
   At 32 founders and three arms, the proposed example yields 96 assignments
   and a 6,912,000 logical-tick ceiling. Use that ceiling as the conservative
   successful-work physical bound until there is a narrower verified bound.
   Reserve startup, failed work, storage and elapsed time independently.
3. **Coordinator.** Use one host-local writer and SQLite with FULL
   synchronous durability. Store commands, plans, allocations, admitted
   jobs, attempts, grants and reservations, events and snapshot references.
   Persist each accepted transition, event and receipt in one transaction
   before acknowledging it. Scope command identity by principal, operation
   and request ID, with canonical payload and target bound. Check current
   authorization first, then exact replay before capacity and revision
   checks. Fence a plan to one logical science job even across different
   submit IDs. Use expected revision for controls and attempt generation
   for worker observations. Local and remote submissions share this
   admission boundary. Import typed evidence into consult idempotently
   by source receipt and snapshot hash when follow-ups are enabled.
4. **Recovery and read projection.** Persist ownership before releasing a
   start ACK. Reconcile boot/process identity, lease, root lock, native prefix
   and receipt after restart. A heartbeat timeout is a reconciliation
   trigger. A late observation from a superseded generation cannot advance
   state or settle reservations. Publish immutable, scoped summaries from
   audited inputs, with digest computed over content excluding the digest
   field itself. Bind event cursors to principal, filter and watermark.
   Recheck scoped consent and grant on every artifact read, including chunks.
   Use only synthetic artifact files for the first slice.
5. **Local policy and threat model.** Distinguish client credentials from
   owner execution grants and from the internal service identity. Expiring
   client access and revoking a local execution grant are distinct events.
   Provide separate operator controls for closing admission and draining
   active work, and keep the emergency latch across restarts. Accept only
   registered IDs at the command boundary. The host resolves all roots,
   binaries, device mappings and export handles. Keep the relay restricted
   to one configured upstream, independent service authentication and
   bounded request and projection handling. Audit command, grant and export
   transitions without recording credentials or raw private content.

### Fixture acceptance

| Scenario | Required result |
| --- | --- |
| Lost ACK, concurrent duplicate commands, full queue, changed body, stale revision | One durable job and receipt for exact replay. A conflict changes no state. Revoked or unauthorized replay reveals no receipt. |
| Kill after command commit, before/after start ACK, after native rename, or before snapshot settlement | Accepted commands survive. No concurrent work for one root/GPU. Exact verified prefix is recovered. A late receipt cannot overwrite newer authority or double-charge the successful work. |
| Grant/STOP changes during startup or retry, clock or budget uncertainty, ownership ambiguity | Mock dispatch remains held at the next permit boundary. An already dispatched invocation settles under its original reservation. Termination and lease release require owned process exclusion. |
| Invalid design, corrupt manifest, changed source, partial prefix, contradictory result | Reject invalid designs, quarantine corruption, label incomplete evidence and retain valid negative findings. Freeze controls and prevent post-outcome confirmatory analysis. |
| Oversized or invalid requests, wrong scope, expired cursor, artifact range/identity error, missing workstation or provider | Bounded explicit error or stale state. No private fields, partial chunk claim or provider dependency. Existing offline consult and native commands pass regressions. |

## Owner-local inventory and P2–P4 commissioning

- **P0 owner-local inventory.** Record the installed source/runner and
  consultation state, the approved route and device/lane policy, competing
  GPU writers, allocation inventory coverage, runtime root/storage authority,
  report custody and disclosure rules, isolated relay endpoint, and the
  actual client integration. Establish that all producers honor the physical
  lease or arrange a genuinely exclusive device window. Keep host settings,
  credentials, key inventories and run roots in owner-local records.
  Live configuration and private inventory remain to be verified.
- **P2 read-only observation.** Use a bounded fixture relay and an approved
  stopped root with its original pinned verifier. Compare projected
  provenance, counts, elapsed/tick accounting and export digest to the
  native receipt. For matched survival use `active>0` for all assigned
  observations and report challenge survival separately among entrants
  (`entry_active>0`), together with early deaths and missing results. Bind
  paired effects to frozen contrasts and keep information on ties and
  denominators. Demonstrate read/write denial, disconnect and recovery in
  the actual client. A portable local CLI is the fallback client.
- **P3 one real panel.** After owner authorization and the canonical route
  and storage integration pass, run the 512-row vector4 restart rehearsal
  and bind its PASS to the exact runtime and GPU profile. Then submit one
  bounded matched panel from the real client. Drain at a complete native
  batch, resume the same identity, interrupt the relay, retry exactly and
  verify the complete experiment and report-only retirement. Use a
  predeclared batch width and budget that make the drain/resume exercise
  possible. Record what the client observed versus what native audit proved.
- **P4 real use.** Run the proposed question → verified result → separately
  frozen follow-up loop. Record token and transfer overhead, GPU accounting,
  elapsed time, operator intervention, scientific denominators and missing
  controls using the acceptance measures in the proposal. Treat a provider
  outage as a test of local continuity. Consider targeted QualPrep only
  after demonstrated real use.

## Review evidence and qualification impact

The OpenAPI 3.1 structure, 31 component schemas and three inline request
examples validated. The selected Assist research, consult, journal, native
launcher/production and overnight tests passed with 91 tests and 128
subtests using CPU-side fixtures and test doubles. These checks cover the
review baseline. The new gateway still needs P1 wire, authorization and
restart tests. Review assurance is same-identity (`REVIEWER_INDEPENDENCE_UNAVAILABLE`).

| Qualification field | Review result |
| --- | --- |
| Existing qualification preserved | Historical private authorities remain in force for their recorded identities. |
| Existing qualification invalidated | None identified by this source review. |
| New capability requiring qualification | Any future claim for the remote vector4 route as an exact integrated runtime. |
| Delta qualification performed | None. |
| Qualification inherited | None for the new route or public snapshot. |
| Representative sentinels used | Offline tests and schema checks above. |
| Remaining targeted qualification | Exact integrated gateway, source, resource, restart and lifecycle identity after real use. |
| Broad requalification required | No. |
| Reason | Planning and baseline verification only. The new route has no execution evidence yet. |

## Implemented public worktree slice

The [gateway operator guide](gateway/README.md) describes the runnable
fixture service, CLI, TLS relay, and approved stopped-vector4 importer.
The OpenAPI implements asynchronous preflight and one field per founder.
The ledger and HTTP tests cover command replay, reconnect, scoped reads,
restart after a killed transaction, partial and corrupt evidence, grant
revocation, relay loss, and artifact integrity. A stopped-root fixture
covers native-verifier invocation and aggregate import without writes to the
source. A second test runs the original stopped-root verifier against the
established production launcher fixture, with compiler and GPU command
doubles.

A dispatch-guard prototype changed the backend identity sealed by the
vector4 benchmark and failed five production fixtures and one overnight
fixture. The change was removed. The original source-identity gate and
existing production entry points are preserved. A native integration needs a
registered managed provider with its own source identity and fresh
rehearsal. It must bind the canonical resource and lifecycle authorities
before a new GPU run, and its admission must enforce a reconciled allocator
and a real GPU UUID lease. Those execution and commissioning stages remain
open. No gateway qualification is claimed.

## Canonical vector4 engineering preflight

Launchpad can compile the existing W32/S2400 panel spec with the same vector4
profile as the local provider. A workstation validation using the explicitly
registered provider, pinned native source, the engineering scope and declared
Baseline deviations reached `PREFLIGHT_PASS` on a disposable two-row plan.
No scientific result or device rehearsal was produced.

Gateway submissions remain held pending an owner-local native grant and
commissioning of the worker with shared GPU admission, cooperative owner
priority, and verified native recovery. Remote scientific execution also needs
its typed publication binding. The fixture API remains independent.

| Qualification field | Result |
| --- | --- |
| Existing qualification preserved | This compile and preflight registration leaves existing routes and their source-bound records intact. |
| Existing qualification invalidated | None identified. |
| New capability requiring qualification | The managed vector4 runtime, if claimed as qualified after real use. |
| Delta qualification performed | None. |
| Qualification inherited | None for vector4. |
| Representative sentinels used | Exact plan equivalence, source pin, Baseline preflight and execution front-door regression. |
| Remaining targeted qualification | Managed vector4 runtime identity, admission, device rehearsal, restart, and lifecycle closeout. |
| Broad requalification required | No. |
| Reason | Development preflight on unchanged native engine source and a separate unqualified profile. |
