# Matched vector4 replication and endurance checks

This workstation extension is off by default. The historical rehearsal cohort
cannot support a fresh-founder claim. A complete private allocation audit and a
real, bounded GPU run through the commissioned coordinator are outstanding.
The code adds no remote operations, credential, queue or execution backend.

## Source and deployment boundary

The public checkout includes the CPU forecast correction, dashboard editor,
endurance probes and owner-side allocation checks. Its coordinator continues
to refuse native GPU execution. The [workstation source patch](../../../../../docs/release/erg-host-adapter/vector4-replication.patch)
records the separate vector4 adapter changes and its offline HTTP tests.
It contains no grant, allocation inventory, ledger or service configuration.

For a workstation integration use an isolated checkout of the matching
commissioned adapter. Preserve its `coordinator.py`, `native.py`,
`investigate.py`, grant handling and local policy. Add the portable
`replication.py`, `endurance.py`, `endurance_https.py` and their public
tests. Merge the changes to `dashboard.js` and `test_cpu_science.py` and the
CPU grant expiry check in `pipeline.py`, keeping any parallel edits. From
the root of that host checkout run `git apply --check "$PATCH"` with
`PATCH` pointing to the downloaded source patch. Apply it only after
the base and context match. The patch targets the installed coordinator
and native worker. It cannot be applied to a fixture-only checkout.
Run all gateway tests, including `test_replication.py`,
before considering a service change. Reconcile any parallel adapter changes
and follow the [deployment checks](PIPELINE.md). No activation or fresh GPU
result is implied by these sources.

## Authorization and allocation

Use the existing ERG bearer and existing native grant. Pipeline dispatch also
requires the grant's `autonomous_followup` permission. All native limits,
owner priority, grant revocation and storage checks continue to apply.
A GPU grant alone says nothing about founder independence.

1. Reconcile all historic founders and fields, interventions, reservations and
   active work across roots. Require one shared Assist registry for concurrent
   writers or suspend allocation while reconciling. Do not infer completeness
   from the public Git tree or one campaign's reservations.
2. Use an owner-only private JSON inventory with `identifiers` (nonempty
   array of unsigned 32-bit integers), `sources` (nonempty array of audit
   references), `observed_utc`, `valid_until` (timestamps with offsets),
   `limitations` (empty), `complete` and `admission_authority` (both true).
   These are owner attestations. Never change the flags on a partial inventory.
   The software can check collisions only against supplied or indexed records.
3. Choose an existing verified completed native job and its latest snapshot.
   Match the parent engine, analysis, control, ordered arms, founder count,
   one field per founder, 57,600 prefix ticks and 14,400 challenge ticks.
   The Assist CUDA spec uses a new unique name, disjoint contiguous
   `first` and `field_first` ranges with `stride` 1 and one contrast for
   each non-control arm against the control in arm order. Keep the spec private.
4. From the clean workstation release use the current trusted public checkout
   to audit public schedules and indexed tables. The command reserves the
   allocation under the existing Assist lock. Use a private registry on fast
   local storage and an unused rule path. Check the revision pins before use.

```sh
./tools/bin/emergence-python -B -m examples.research.duet.autopilot.gateway.replication \
  --inventory "$INVENTORY" --spec "$SPEC" --registry "$REGISTRY" \
  --public "$PUBLIC_CHECKOUT" --expires-at "$EXPIRY" --output "$RULE"
```

5. Install the resulting JSON object under the verified parent snapshot ID
   in `replication_reservations` in the existing workstation policy, preserving
   all other settings. Keep the file owner-only. Policy is reloaded at dispatch.
   A reservation must cover the full elapsed allowance. Extend expiry only
   within the same attested validity window. Changes to assignment, manifest,
   coverage, source or registry binding require a new review. Never recycle
   a reservation, even when output generation fails after the registry write.

## Researcher workflow

After authenticated `research_resume`, `get_pipeline` and `list_capabilities`,
read the parent via `get_job`, `get_summary` and `get_plan`. Copy the frozen
parent proposal, preserving the scientific design. Set `design_role` to
`replication`, `parent_job_id` to the verified job and `parent_snapshot_id`
to its latest verified snapshot. Send this as an ordinary `edit_pipeline`
append with a current source revision, grant, unique request ID, expected
queue revision and `review_after` set to true. Do not mark the entry
independent of its parent. Use the same ID and body after an uncertain reply.
The dashboard can edit a waiting replication and preserves the parent linkage.

The queue pins the private allocation identity. A waiting entry blocks a
competing preflight. The first successful freeze consumes the one allocation
for that snapshot, including if a standalone preflight expires unused. Avoid
speculative standalone preflights. A changed rule, expired authority or
unverified parent blocks dispatch. Check the hold, correct the binding or
replace the waiting entry, then resume with the current revision.
Never convert a failed replication into historical replay automatically.

Retrieve the final job, plan and summary. Match the receipt, analysis, plan
and snapshot digests, founder count, pairing, missing rows, controls and
limitations. The remote allocation reference is opaque. The local report
contains the reproduction recipe. A completed audit alone cannot establish
statistical confirmation. The native engine, registered provider, Launchpad
and report-only retirement path are unchanged. No qualification is inherited
for the new allocation path.

## Bounded endurance checks

Run these from an isolated pinned checkout under supervision, with new private
report paths. The first uses disposable synthetic data, no network listener and
no hardware grants. It exercises 48 panels, 17,280 rows, two ledger reopens,
idempotent retries, an end review gate and a heartbeat interval below 15 seconds.
Add `--quick` for the accelerated rehearsal. The second checks the existing
HTTPS connection to `https://pmcontrolworkbench.com` every 15 minutes for
48 hours. It rejects any other origin. It records only timestamps,
durations, source, queue revision and status. Access denial ends the check.

```sh
./tools/bin/emergence-python -B -m examples.research.duet.autopilot.gateway.endurance \
  --report "$FIXTURE_REPORT"
./tools/bin/emergence-python -B -m examples.research.duet.autopilot.gateway.endurance_https \
  --config "$CLIENT_CONFIG" --report "$HTTPS_REPORT"
```

Require completed reports. Neither check demonstrates continuous real GPU work,
availability between samples, a production restart or ChatGPT Action discovery.

## Rollback

Before deployment retain the current service checkout, unit settings, owner
policy and ledger. Remove unused approvals to close new replication admission.
Drain active work and reconcile waiting items before any version switch.
Never roll back to an older ledger or erase plans, registered keys or reports.
Use the previous service checkout with its original overrides only when no
work requires the new continuation code. Verify the four authenticated reads
and compare queue identities and revisions. The read-only probe and isolated
test can be stopped independently of the gateway. Interrupted checks remain
incomplete.
