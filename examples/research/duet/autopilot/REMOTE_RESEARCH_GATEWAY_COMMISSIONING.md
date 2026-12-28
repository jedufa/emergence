# Remote Research Gateway commissioning

This record covers the deployed history and read interface exercised on
28 December 2026. Its first verified release was
`9983911f0b5d7e47a2ac171636a3a8ff838d66ee` on both the workstation and the relay.
The services were then updated to `1a6737f812448f4af04175db7a1fc40acda70724`
with tests for explicit terminal status after a process exits. The two services
retained the existing database and TLS ingress. The workstation update
`24447842c` preserves the job API's whole-second ETA when the native monitor
reports fractional seconds. Native admission
remained disabled throughout this exercise.

| Capability | Before | Verified result |
| --- | --- | --- |
| Local campaign visibility | Active process samples | Persistent job ID, state, denominators, and report digest across exit and gateway restart |
| Remote continuation | Separate status, list and event requests | Bounded `research_resume` dossier and surviving event cursor |
| Evidence | Synthetic fixtures and a stopped-root import command | Retained report reconciliation with exact local export approval. Scoped summary handle renewal passed offline. |
| Credentials | One existing bearer | Separate overlapping replacement tested on public HTTPS. The original remains valid through its existing expiry. |
| Native execution | Disabled | Vector4 compiled offline at 72,000 absolute ticks against the canonical lifecycle contract. Launchpad registration and real admission remain open. |
| Autopilot GPU investigation | Local tools and independent CPU research | Existing local tools preserved. Shared native admission and real autonomous follow-up remain open. |

## Acceptance matrix

| # | Result | Evidence |
| --- | --- | --- |
| 1 | BLOCKED | Public authenticated status showed a complete CUDA compute process query and a real local process. History and a 2,105-byte fixture artifact passed over HTTPS. The existing bridge was outside this deployment and was not exercised end to end. |
| 2 | BLOCKED | Public `get_job` for `campaign-ac4485cd6c44ea18fd22` returned `reported_complete`, 131,072 of 131,072 rows and 19 batches before and after restart. The producer's retained report checksum and aggregate denominators reconciled. The report-only closeout retired the raw rows, so independent raw audit is unavailable for this panel. |
| 3 | BLOCKED | Offline vector4 compile and translation passed. The canonical Launchpad route lacks the Duet profile registration and science sidecar integration. No owner-approved numeric commissioning grant was found and CUDA was occupied during the commissioning probe. |
| 4 | PASS | Gateway tests cover fixture replay, changed request IDs, stale revisions, grant and credential expiry, revocation, and invalid or unsupported requests. Native requests remain fail-closed. |
| 5 | NOT RUN | Local occupancy was observed. Cooperative owner contention and controlled disk, VRAM and thermal holds for a managed native job remain to be exercised. |
| 6 | BLOCKED | The public history payload was identical after restart and its event cursor returned an empty delta. Relay version rollback preserved authenticated status. Native tunnel-loss recovery, batch retry accounting and workstation reboot remain untested. |
| 7 | BLOCKED | Public fixture export matched its manifest hash and exact length. Native aggregate projection was checked locally against the sealed report. Its scientific summary requires explicit local export approval. |
| 8 | BLOCKED | A fresh CLI invocation retrieved the resume dossier. No real two-stage GPU investigation ran and no new ChatGPT connector session was commissioned. |
| 9 | PASS | Tests cover scoped operations, authorization, read-only independence, export revocation, and bounded exports. Public HTTPS and overlapping credentials passed. Both services returned to their previous revisions during a rollback rehearsal and were then updated again. |
| 10 | NOT RUN | The public resume dossier was 2,585 compact JSON bytes with a 0.364-second median CLI round trip over three calls. Matched native overhead, time to verified scientific insight, operator interventions and agent token reduction remain unmeasured. |

The retained report's exact SHA-256 is
`b36147557bbd387c6858e7e6ea5d80a2250bb25572661b7d61a7bafb4d34bbf2`.
Its result is report-derived. A `verified_complete` result requires the original
native verifier against a still-available, approved run root.

## Resume commissioning

Configure the published OpenAPI schema with the authorized deployment URL
and supply the owner-issued bearer through the client's secure configuration.
The workstation CLI reads the `token` field directly from its private
configuration file. Call `research_resume`, then `get_job` with the campaign
ID above. Call `poll_events` with the campaign ID and save the returned cursor
for the next poll. Record the status and IDs.
If the client has a secure replacement-credential field, verify the same
requests using the newly provisioned bearer before retiring the original digest.

For native commissioning, bind the existing vector4 provider to the canonical
Launchpad profile and science publication contracts, then reconcile the
owner-local allocation inventory. Use approved bounds for total GPU seconds,
wall time, storage and physical attempts. Select the smallest authorized
matched panel on an available GPU, verify same-plan resume and owner-first
holds without disturbing local workloads, then exercise the deterministic
independent follow-up. Keep native admission disabled until those dependencies
are satisfied.
