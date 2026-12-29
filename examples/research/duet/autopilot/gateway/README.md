# Duet research gateway

The gateway serves the [typed wire contract](../remote_gateway.openapi.json)
from a source checkout. Start with the [ChatGPT operating guide](CHATGPT.md)
for the deployed route. Public source includes the fixture, allowlisted
analysis, stopped evidence projection and bounded CPU studies. Native GPU
execution requires the separately commissioned workstation adapter; inspect
the live capabilities rather than infer readiness from public source. Read
the [implementation plan](../REMOTE_RESEARCH_GATEWAY_IMPLEMENTATION.md)
for the remaining commissioning gates.

## Queue experiments across conversations

The [science pipeline](PIPELINE.md) lets a researcher add, reorder, replace
or remove future experiments and inspect estimated durations, completed
work and review stops. The PC runs the queue in its existing coordinator.
The feature is off by default. The public checkout supports synthetic tests.
A workstation with the separately commissioned native adapter can admit
eligible vector4 panels under its existing owner policy and grants.

See [matched replication and endurance checks](REPLICATION.md) for the
optional workstation extension and the two bounded test procedures.
Publishing the extension does not activate it on a running gateway.

## Researcher workflow (preferred for ChatGPT and Codex)

Use the researcher-side client rather than manually assembling HTTP requests.
The live capability registry and owner grant are authoritative: a native
template must advertise a pinned engine and passed rehearsal before planning.
The client never creates, requests, selects or expands grants and never
substitutes the fixture for a native run.

With a private client config outside Git, optionally use `token_env` instead
of `token` to reference an injected credential (exactly one is required).
Set `use_environment_proxy: true` only when the trusted client environment
requires its configured HTTPS proxy; TLS certificate checks remain enabled,
redirects remain refused and loopback HTTP cannot use this option. The relay
and workstation transport are unchanged.

```bash
python -m examples.research.duet.autopilot.gateway.researcher overview --config CLIENT
python -m examples.research.duet.autopilot.gateway.researcher panel --config CLIENT \
  --spec PANEL.json --state CONTINUATION.json
python -m examples.research.duet.autopilot.gateway.researcher panel --config CLIENT \
  --state CONTINUATION.json --submit --grant APPROVED_GRANT --wait 120
python -m examples.research.duet.autopilot.gateway.researcher panel --config CLIENT \
  --state CONTINUATION.json --wait 120 --evidence SUMMARY.json
python -m examples.research.duet.autopilot.gateway.researcher job --config CLIENT JOB_ID
```

The compact panel file supplies the scientific question, alternatives, control,
founders, arms and explicit GPU/wall/storage budgets. Here is an illustrative
native exploratory panel (adjust budgets to your actual approved grant):

```json
{
  "founders": 16,
  "arms": ["blank", "copy", "fresh"],
  "control_arm": "blank",
  "question": "Does copying change final survival?",
  "hypothesis": "Copy improves survival.",
  "alternative": "No improvement relative to blank.",
  "prediction": "Positive paired copy effect.",
  "falsifier": "Nonpositive paired copy effect.",
  "budget": {
    "max_gpu_seconds": 300,
    "max_elapsed_seconds": 420,
    "max_artifact_bytes": 4294967296
  }
}
```

Shorthand arms set mode blank/copy/fresh, law 0 and intervention 0. For
other designs supply explicit arm objects (arm_id, mode, law, intervention).
The client expands the default native template, exploratory role, one field,
57,600 + 14,400 tick horizons, width 128, exact logical tick ceiling, live
engine hash and matched survival analysis; the full resolved design is
visible in the frozen plan before explicit submit. Override horizons, width,
design role and parent IDs only deliberately. The server may reject even
a schema-valid design when the installed route does not support it.
The fixture is available only by selecting its template explicitly.

Without `--submit`, a new workflow only preflights. With `--submit --grant`,
that explicit intent is persisted before issuing a request: subsequent calls
with the same private continuation resume that exact plan and grant, replaying
the same request body/ID if a reply was lost. Pass the original spec only at
creation; use a new continuation for a revised experiment. Held, expired,
interrupted and rejected states are returned rather than silently resubmitted.
Treat the wait duration as a polling budget, not the campaign deadline;
an in-flight HTTP call may extend it. Interrupting the client does not cancel
a local job. Protect continuation files (owner-only, separate from Git) since
they contain scientific metadata, but never credentials. The command displays
compact JSON by default; use `--pretty` before the subcommand for indented output.
Job summaries retain audit class, complete denominators, contrasts, limitations
and snapshot/receipt identities. Report physical/logical throughput separately
and distinguish native active time from managed elapsed or charged GPU time.
The client metrics identify HTTP read/mutation counts, cumulative API time
and total invocation time (not hardware time or measured token consumption).
The optional evidence output is an approved bounded summary, hash-checked and
written without replacing a different file.

For environments without a full Emergence checkout, produce a small explicit
client-only bundle from trusted source:

```bash
python -m examples.research.duet.autopilot.gateway.researcher bundle erg-client.zip
```

Extract the archive into a fresh directory, install the project's jsonschema
dependency if needed, and run `python researcher.py --help` or the same
subcommands above. The archive excludes credentials, results, policy, host
execution and state. It contains the versioned wire schema and existing
client transport, so no deployed API schema or engine identity is hard-coded
into the researcher workflow. Fetch the latest approved client source when
an actual contract change is reported; do not bypass schema validation.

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
labelled synthetic. Setting `admission_enabled` false closes new admission.
Setting `emergency_stop` true holds queued and running work at the worker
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

## Shared D2 preview in the candidate contract

The [OpenAPI document](../remote_gateway.openapi.json) describes the candidate
workstation and relay pair. Check the **served** contract and
`list_capabilities` before using it. When the shared D2 sources are installed,
the two disabled templates `duet.d2.cpu.v1` and `duet.d2.cuda.v1` advertise
`D2Parameters`. A partial installation leaves the existing routes available.

To check a design, give `preflight_experiment` a new request ID and a
`D2Proposal`. Copy the matching template, source revision and engine digest
from discovery. Supply the question, hypothesis, alternative, prediction
and falsifier. Set `parameters` to the complete [science request](../../shared/request.json),
with the explicit backend matching the template. The same local validator
checks both routes. A stale revision or engine returns 409. An invalid design
returns 422 without a preview.

A valid design also returns 422 with `capability_unavailable` and
`preview.admitted=false`. Compare `semantic_sha256` for the scientific
design and `execution_sha256` for backend and scheduling choices. The preview
counts assignments and logical world-ticks. It carries no authorization or
claim of observed performance. It creates no build, frozen plan, reservation,
command, job or checkpoint. Pipeline appends and replacements containing
these templates fail atomically. An eligible local route still needs separate
remote commissioning, an approved allocation and an owner grant. Existing
grants apply only to their original templates. Keep the workstation, relay
and client contract aligned using the [deployment and rollback procedure](PIPELINE.md#installing-on-an-existing-gateway).
