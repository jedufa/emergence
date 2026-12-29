# Run a sequence of experiments across conversations

[Research roadmap](../../../../../ROADMAP.md#start-here) · [Gateway setup](README.md) · [OpenAPI](../remote_gateway.openapi.json) · [Peer research tracks](../../../../../docs/release/CPU_GPU_RESEARCH_TRACKS.md)

Ask the connected researcher to queue three approved panels, stop after the
second for review, and show how much work is ahead. Close the chat. By default the PC
admits one proposal at a time. Independent CPU and GPU studies can overlap. Tomorrow a new conversation can find the
verified results, replace the third proposal and resume. No conversation,
Codex process or model has to stay open.

The workstation must stay available for execution. Hetzner authenticates and
forwards requests. The existing PC coordinator owns the queue in its local
SQLite ledger and uses the installed Autopilot gateway worker. An accepted
sequence continues during a tunnel outage. Edits during an outage cannot be
acknowledged. Reconnect and verify the receipt. No second queue, bearer,
scientific archive or GPU scheduler lives on the relay.

## Researcher operations

Start with `research_resume`, then `get_pipeline` and `list_capabilities`.
Check the host heartbeat, current grants, remaining resources, exact engine
and route. The optional `pipeline` section in resume appears when enabled.
An old server may lack the routes. The existing client, relay and authorized
ChatGPT connection use the same contract under `/emergence/api/v1`.

| Operation | Request | Result |
| --- | --- | --- |
| `get_pipeline` | GET `/pipeline` | Revision, pause reason, active job, ordered proposals, progress, estimates and last ten changes |
| `get_pipeline_item` | GET `/pipeline/items/{id}` | Immutable entry, digest, state and linked job even after replacement, removal or completion |
| `edit_pipeline` | POST `/pipeline` | Durable change receipt with item IDs and new revision |
| `get_job`, `get_summary` | Use the linked job ID | Worker holds, exact progress, audit status and policy-approved evidence |

Every edit includes a unique `request_id` (16–96 characters), the current
`expected_revision`, an `action` and a short `reason`. Save the exact request
until acknowledged. Replaying the same content and ID retrieves the same
receipt. Changing its content conflicts. On a stale revision read the queue
again and reconsider the edit. Another client or the worker may already have
acted. Use a new request ID for a new decision. Concurrent edits are serialized.

| Action | Additional fields | Effect |
| --- | --- | --- |
| `append` | `entries` in execution order | Atomically accept 1–16 proposals within 64 KiB, up to 64 waiting per principal |
| `move` | `item_id`, `position` | Move a waiting item to a zero-based position among waiting items |
| `replace` | `item_id`, `entries` containing one new proposal | Keep the old record and return both IDs, old first |
| `remove` | `item_id` | Withdraw that waiting item |
| `clear` | None | Withdraw all waiting items, preserving the active job and all history |
| `pause` | None | Stop future admissions. The admitted job can finish |
| `resume` | None | Acknowledge a review or hold and permit the next admission |

For a long list, pause before sending several appends and resume once the
order is correct. The first accepted proposal otherwise becomes eligible on
the next worker pass. To follow changes, pass `after_revision` to
`get_pipeline`. Continue from the last returned change while `more_changes`
is true. Progress samples do not increment the queue revision. Read the
current job for details. An admitted job has its own `control_job` operation,
revision, capabilities and recovery rules. A queue edit cannot cancel it.

### A synthetic rehearsal

Use an isolated fixture instance and its private client configuration.
The following example uses the existing gateway client from the repository
root. It builds an edit using the installed contract's synthetic proposal.
It writes one request locally so a lost response can be retried unchanged.
The fixture policy in [the gateway guide](README.md) covers these two items.

```sh
export ERG_CONFIG=/absolute/private/fixture-client.json
export EDIT="$(mktemp)"
python3 -B - <<'PY'
import os
from pathlib import Path
from uuid import uuid4
from examples.research.duet.autopilot.gateway import panel, wire
from examples.research.duet.autopilot.gateway.client import Client

client = Client.from_config(os.environ["ERG_CONFIG"])
status, queue = client.call("get_pipeline")
assert status == 200 and queue["enabled"] and not queue["items"]
example = wire.SPEC["paths"]["/plans/preflight"]["post"]["requestBody"]["content"]["application/json"]
proposal = example["example"]["proposal"]
assert proposal["template"] == panel.FIXTURE
proposal["engine_sha256"] = panel.ENGINE
proposal["parameters"].update(founders=4, max_batch_width=3)
proposal["budget"].update(max_logical_world_ticks=864000, max_gpu_seconds=10,
                          max_elapsed_seconds=120, max_artifact_bytes=50000)
entry = dict(proposal=proposal, source_revision=queue["source_revision"],
             grant_id="fixture-grant", review_after=False)
body = dict(action="append", request_id=uuid4().hex, expected_revision=queue["revision"],
            reason="Check reconnection and review", entries=[entry, dict(entry, review_after=True)])
Path(os.environ["EDIT"]).write_bytes(wire.encode(body))
PY
python3 -B -m examples.research.duet.autopilot.gateway call --config "$ERG_CONFIG" edit_pipeline --body "$EDIT"
python3 -B -m examples.research.duet.autopilot.gateway call --config "$ERG_CONFIG" get_pipeline
```

The two items should each finish with 12 committed synthetic rows. The
queue then pauses with `review_requested`. Use the item IDs in the receipt
to retrieve their jobs and summaries. A typical later edit looks like this
when the current revision is 5.

```json
{"request_id":"example-resume-00001","expected_revision":5,"action":"resume","reason":"Reviewed both fixture summaries"}
```

## Scientific decisions and estimates

Each entry pins `source_revision`, `grant_id`, `review_after` and a
`PanelProposal` or `CpuProposal`. Include the question, hypothesis, alternative, prediction,
falsifier, matched controls, analysis and budgets. Preview checks route,
engine, grant and design shape. The worker repeats admission at the front
of the queue, when it can freeze the actual assignment and submit within
the ten-minute plan lifetime. Waiting does not start a deadline, reserve
future compute or guarantee that capacity and grants will still be available.
A source change requires reviewing and replacing waiting entries.

The scheduler continues after a verified complete result with matching
source, plan, job, receipt and all assigned rows accounted for, including
early extinctions. Negative results count. An explicit review, failure,
cancellation, quarantine, rejected admission or unverified result pauses
the sequence. A held or interrupted job keeps its slot. Use the original
worker's recovery procedure for its exact prefix. Never replace it with a
fresh assignment as a silent retry. A restart recovers the queue and job
link even when human reconciliation of the native run is required.

The forecast uses native status first, then committed row throughput,
then verified comparable panels. Same-batch samples take priority. Where
measured, only active batch time scales with batch count. CPU estimates
use median elapsed time on the same engine and parameters. Start with
a bounded explicit pilot when uncalibrated. A missing estimate stays
unknown. The finish time uses overlapping CPU and GPU clocks where
permitted. Review gates, unresolved prerequisites, stale workers and holds
can suppress estimates. `remaining_cap_seconds` sums remaining allowances.

The [operator guide](CHATGPT.md) lists the supported scientific templates,
controls, ordering, review and conditional execution rules. The scheduler
runs only declared studies. It cannot call a model or invent new science.
Repeating a panel on the historical cohort cannot create independent origins.

## Installing on an existing gateway

1. Preserve the commissioned adapter, owner controls, allocation inventory
   and evidence lifecycle. Integrate changes into clean staging checkouts,
   retaining native admission and grant loading. Check both versions with
   the gateway tests. The public checkout alone cannot launch the native
   worker. Pin a clean CPU science checkout containing the D4 and Investigator
   entry points. Configure the workstation's optional `science_cpu` grant
   with `principal`, `grant_id`, `expires_at`, `templates`, `max_seconds`,
   `checkout` (absolute path) and `revision` (full commit). CPU work also
   requires analysis and export scopes. Each deterministic CPU replay has
   its own original deadline and one bounded subprocess slot.
   On the relay set `dashboard_origin` to the exact HTTPS origin without
   a trailing slash. Include the dashboard assets and serve the combined
   contract at `/openapi.json` under the API prefix.
2. Use the same combined OpenAPI on the workstation, Hetzner relay and
   connected client. Preserve the authorized origin, TLS, tunnel, private
   credentials and existing scopes. The queue needs `read` for inspection
   and `read`, `submit` and `control` for edits and dispatch. Only the owning
   principal can edit the queue. Rehearse the signed relay and fixture flow
   with separate state. Recheck source bindings, release inventories and
   native commissioning after integration. The adapter-specific tests
   require the installed native module and do not start its GPU worker.
3. At a safe maintenance boundary stop the service and back up the existing
   private ledger. Restart under its existing service supervisor with the
   upgrade. No new daemon is required. Set `"pipeline_enabled": true` only
   in the workstation policy when ready. The option defaults off. Fixtures
   require their two original switches. Native dispatch requires its own
   live admission, a current grant with `autonomous_followup` and verified
   rehearsal. Retain the owner's device priority and emergency stop.
4. Verify `research_resume` over the authenticated public route, check
   `get_pipeline`, exercise the fixture and confirm reconnection. Before
   relying on the GPU path, rehearse a separately authorized small native
   panel, verify the linked receipt and test owner contention and recovery.
   A test fixture cannot establish hardware readiness.
5. For rollback, pause the queue and reconcile any admitted job. Disable
   pipeline dispatch and stop the process before changing versions. The
   additive tables survive rollback. Preserve the live ledger and
   never restore an old backup over newer admissions.

### Why use the existing ledger

A single local writer can commit the job and queue transition together.
A failed admission rolls back the plan, reservations and commands to a
[SQLite savepoint](https://www.sqlite.org/lang_savepoint.html). Unique
principal-scoped request IDs and stored receipts follow the
[retry design described by AWS](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/).
The existing expected-revision convention applies the same lost-update
protection as [conditional writes in HTTP](https://www.rfc-editor.org/rfc/rfc9110.html#section-13.1.1).
A second writable inbox on Hetzner would need reconciliation after lost
acknowledgements and could accept an edit after the PC had already started
the next job. The tradeoff is that remote edits need a working tunnel.
