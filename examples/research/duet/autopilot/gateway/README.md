# Duet research gateway

The gateway serves the [typed wire contract](../remote_gateway.openapi.json)
from a source checkout. It runs synthetic matched panels and allowlisted
analysis and exposes approved stopped vector4 evidence. A workstation with
a current owner grant and a verified rehearsal can also execute a bounded
native Duet panel.

## Run locally

Run from the root of a pinned checkout. Store the gateway database, owner
policy, client credential file and optional relay key outside Git, on an
operator-approved local filesystem. Use mode 0700 for the state directory
and 0600 for policy and credential files. The service reloads policy for
requests and between fixture steps. Replace policy files atomically.

The following owner policy has one fixture principal and one cumulative
execution grant. Set a future UTC expiration and use the SHA-256 digest
of a privately generated high-entropy token. The relay policy needs only
the principal records. For credential rotation, provision the same optional
`replacement` record with `token_sha256` and `expires_at` on both hosts.
Verify the new credential through public HTTPS and the intended client before
promoting it and retiring the former digest. Keep the token solely in
owner-local client configuration or the client's supported secure credential
store. An optional `read_access` map gives a separate
principal read visibility to named job IDs. This map never grants control
over jobs or access to the original principal's receipts.

```json
{
  "fixtures_enabled": true,
  "admission_enabled": true,
  "emergency_stop": false,
  "principals": {
    "researcher": {
      "token_sha256": "<64 lowercase hexadecimal characters>",
      "scopes": ["read", "submit", "control", "analysis", "export"],
      "expires_at": "<future UTC timestamp>"
    }
  },
  "grants": {
    "fixture-grant": {
      "principal": "researcher",
      "expires_at": "<future UTC timestamp>",
      "max_jobs": 4,
      "budgets": {
        "max_logical_world_ticks": 30000000,
        "max_gpu_seconds": 14400,
        "max_cpu_seconds": 30,
        "max_elapsed_seconds": 30000,
        "max_artifact_bytes": 500000000
      }
    }
  }
}
```

The client config contains `origin` (for example
`http://127.0.0.1:8765`) and `token` (the corresponding bearer).
The service uses a private, versioned SQLite ledger with one writer.
Stop the service before an offline import or version rollback and preserve
the ledger. An unknown ledger schema fails closed. Expired export data is
evicted from the live database view, while metadata preserves handle expiry.

```bash
./tools/bin/emergence-python -m examples.research.duet.autopilot.gateway serve \
  --policy /path/to/owner-policy.json --state /path/to/gateway-state

./tools/bin/emergence-python -m examples.research.duet.autopilot.gateway call \
  --config /path/to/client.json list_capabilities
```

Use the preflight request example in the OpenAPI contract and the fixture
engine digest from capabilities. Pass its exact JSON with
`call --config … preflight_experiment --body …`. Poll `get_command --id …`
until applied, then fetch the returned plan with `get_plan --id …`.
Submit its ID and digest with the local grant ID and a fresh request ID.
Repeat the same command content and request ID on a lost response. Reconnect
using `research_resume` for current holds, remaining local grants and the
most recent job and summary IDs. Use `get_job`, `get_summary` and
`poll_events` for details. The latter
returns a cursor at the page boundary for later deltas. Fixture results are
labelled synthetic. Setting `admission_enabled` false closes fixture admission.
Setting `native_enabled` false closes native admission. Setting `emergency_stop`
true holds queued and running work at the worker
boundary. Resume requires the current revision and owner authority.
Removing the execution grant holds further work and denies grant-bound
exports. Expiring a client credential removes access independently.

Use `download --config … ARTIFACT_ID OUTPUT` for approved artifacts. The
client checks handle, size, offset, per-chunk digest and final digest, then
publishes the reconstructed file without overwriting an existing file.
For an expired summary export, call `renew_summary_artifact` with its exact
saved manifest hash and a fresh request ID, then download the same handle.
Renewal requires current export scope and the original evidence approval.
Any installed client can use the same OpenAPI operations after actual
transport commissioning.

## Observe an existing stopped result

An operator can import one complete matched panel through the original
source verifier. Set fixture admission off for a read-only installation.
Use an owner-only approval file with these keys.

- `root` names the exact stopped vector4 root. `checkout` names the
  original pinned checkout with the production verifier.
- `manifest_sha256` binds the exact `inputs/manifest.json` bytes.
  `source_revision` binds the original Git revision.
- `spec` holds the corresponding [Assist experiment specification](../../../../../tools/assist/README.md).
  Its native plan bytes must match exactly. `control_arm` identifies the
  control and every frozen contrast must pair it with one treatment.
- `principal` identifies the approved recipient.

```bash
./tools/bin/emergence-python -m examples.research.duet.autopilot.gateway observe-stopped \
  --policy /path/to/owner-policy.json --state /path/to/gateway-state \
  --approval /path/to/approval.json
```

The observer holds the native shared lock, validates the bounded sealed
prefix, and invokes the original production verifier with `--verify`.
It imports only counts, paired effects, timing, and provenance digests.
It leaves input files, seeds, native logs, device IDs and raw outputs at
their existing custody roots. Existing root retention remains subject to
the canonical lifecycle. This read-only procedure cannot import a live,
partial, corrupt or unpinned panel.

## Relay and commissioning

Start the workstation listener with a separate `--relay-key` file holding
32 random bytes encoded in hexadecimal. In this mode the listener
authenticates signed assertions and reloads the principal and execution
policy locally. The relay verifies the remote bearer, uses a fixed loopback
upstream, and signs the exact request target, body and principal. Assertions
have a limited time window and consume durable one-time nonces.

The relay command requires `--policy`, `--relay-key` and `--upstream`.
Its TCP listener requires `--cert` and `--tls-key`. An existing TLS reverse
proxy can instead forward to a mode-restricted Unix socket with
`--socket-activation` and a matching systemd socket unit. The relay accepts
exactly one inherited listening Unix socket in this mode. The upstream must
be the fixed loopback listener of the dedicated authenticated tunnel.
The relay spools no requests and reports upstream unavailability as 503. During disconnect the host's local transaction loop
continues independently.

The public source branch lacks the required canonical lifecycle/CRCA
ancestry and registered Duet execution profile. The vector4 launcher also
seals its backend code in the measured source inventory. A managed dispatch
guard changes that identity and needs separate source integration, native
proof and a pinned rehearsal rather than a relaxed existing source gate.
Real launch, host GPU exclusion, private allocation inventory and
connected-client native commissioning remain outstanding.

## Host monitoring

Authenticated read access to `GET /status` includes a cached `monitoring`
projection sampled every ten seconds outside request handlers. It uses the
Resource Manager's device and CUDA process query, plus a bounded power query.
Reported GPU availability describes observed hardware independently of the
disabled native submission capability.

The owner may set `monitor_roots` to an array of absolute campaign directories
in the private workstation policy. Campaign progress is discovered from
active GPU processes only within those approved roots. Set `monitor_owner`
to the read principal authorized to retain campaign history. The same campaign
ID persists across process changes. When the process is no longer observed and
no terminal evidence is available, the registry records `unknown`. For
previously observed campaigns, it checks the exact known status file for an
explicit terminal state under the unchanged manifest identity. This check
does not acquire the campaign's lock or delay owner work.
A compatible sealed report establishes `reported_complete` after verification
of its retained checksum and internal counts. `verified_complete` is reserved for
the native evidence verifier. Paths, command
arguments, hardware UUIDs and host PIDs are omitted from the remote response.
Process IDs are opaque and include process start identity. Campaign status
and the committed batch prefix are observational and require native audit
before scientific use. Elapsed process time includes its startup time.
Graphics-only processes are outside this compute-process projection.

`observed_at` identifies the sampling time. A null monitoring field means
telemetry is unavailable. A private
`approved_report_sha256` list names exact retained report bytes allowed for
summary and artifact access. The compact projection includes observed
denominators and supported contrasts. Unavailable measurements stay null.
The native artifact verifier remains the route for independent re-audit
where the original stopped root is still available. Raw local reports and
checkpoint payloads require a separately approved projection.

## Request and approve a native grant

Call `request_grant` through the authenticated API to submit a purpose, expiry,
GPU seconds, elapsed seconds, storage, and attempt and queue limits. The
request returns an ID. Poll `get_grant_request` with that ID and use the returned
`grant_id` for `submit_experiment` once the request is approved. A repeated
submission with the same request ID and body returns the current decision.

Run the owner commands on the gateway workstation.

```bash
erg-grant list
erg-grant approve REQUEST_ID
erg-grant deny REQUEST_ID
erg-grant revoke REQUEST_ID
```

Manual approval issues the limits shown in the request. The script updates
the running gateway's ledger, and the decision takes effect immediately.

Auto-approval is opt-in. Point it at an existing owner-approved native grant.
Eligible requests must come from that grant's principal and fit its scope,
expiry and limits. Approved requests draw from the parent grant's shared
budget and queue. Turning auto-approval off sends future requests to manual
review. Use `revoke` to withdraw a grant already issued.

```bash
erg-grant auto-on erg-duet-native-commissioning-v1
erg-grant auto-off erg-operator
```

## Native commissioning grant

A local `native_grants` entry owns its cumulative GPU seconds, elapsed seconds,
storage bytes, physical worker attempts, queue bound and expiry. The gateway
admits one native GPU worker at a time through the same coordinator.
`native_enabled` and a locally verified `native_rehearsal` receipt enable the
commissioned template. Read the current grant and remaining reservations from
`research_resume`. Scope and limits are owner-local policy.

The initial scientific route accepts exploratory panels on up to 38 founders
from the public rehearsal cohort, one matched field per founder, the existing
13 conditions, 57,600 development ticks and 14,400 challenge ticks.
Batch width is at most 128. A request reserves at least four GiB of canonical
storage and 120 seconds for startup and execution. Every panel must include
a matched control and its scientific question, hypothesis and falsifier.
This cohort has been used previously. Fresh-founder replication is held pending
reconciliation of the private allocation inventory.

Owner or uncoordinated GPU activity holds a new worker. Activity observed
during native work requests a stop at its next committed batch. The same
device lock covers commissioning and managed native workers. Uncoordinated
launchers can begin before their activity is observed. Coordinated owner
launches remain necessary for strict mutual exclusion.

Pause and cancel act at the native batch boundary. After a worker restart or
an interrupted native panel, the gateway holds the saved job for explicit
local evidence reconciliation. Native remote resume is currently unavailable.
Rehearsal restart uses the original native controller and a frozen plan.

Successful native results pass the original verifier and retain their paired
denominators and controls. The report-only closeout publishes a self-contained
Markdown report and retires the exact native root before exposing the terminal
summary. Physical worker time includes compilation and startup in the
conservative GPU charge. Native results remain explicitly unqualified.
