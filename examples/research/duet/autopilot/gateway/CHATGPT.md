# Operate the Emergence Science Pipeline from ChatGPT

[Live OpenAPI](https://pmcontrolworkbench.com/emergence/api/v1/openapi.json) · [Dashboard](https://pmcontrolworkbench.com/emergence/api/v1/dashboard) · [Coordinator setup and recovery](PIPELINE.md)

Use the authorized ERG connection at `https://pmcontrolworkbench.com/emergence/api/v1`. Its owner imports or refreshes the **live** OpenAPI document in the existing Action and selects API key with Bearer authentication. Retain the approved principal's credential in the connection's secret store. Never paste secrets into a prompt, proposal, URL or report. The internal relay key stays on the servers. The dashboard accepts the ERG bearer for the current page. Sign out after use.

## First message in a new conversation

> Use the authorized Emergence gateway. Call research_resume, get_pipeline and list_capabilities. Recover active work, the most recent verified results and open decisions. Check available grants and budgets. Investigate [question] using only supported studies. Record competing explanations and stopping criteria, queue independent work explicitly, and pause at the first scientific decision. Return item IDs, uncertainties and the next check.

If any of these operations is absent, refresh the connected Action and repeat these calls in a fresh conversation. The gateway can publish a schema. It cannot change a conversation's attached tools or grant consent to a write. Unattended execution starts only after the PC has acknowledged the requested edits.

## Read and recover

1. Check `worker_fresh`, `enabled`, grants, current device holds, `pause_reason`, `active_job_id` and `active_cpu_item_id`. Read the ordered `items`, `recent` (up to 16) and `changes`. For older history paginate `get_pipeline(after_revision=0)` from the last change while `more_changes`. Never reconstruct order from a chat transcript.
2. Fetch `get_pipeline_item` for relevant IDs. Compare the immutable question, alternative, prediction, falsifier, template, exact parameters, controls, revision, digest and lineage. CPU items carry a compact `evidence` receipt. For a GPU job read `get_job`, `get_plan` and `get_summary` and verify the source, allocation, committed rows and audit. Use scoped artifacts when needed. Preserve negative results and limitations. A missing or incomplete audit requires review.
3. Use `research_status` for workstation telemetry. `estimate.seconds` is a forecast, `cap_seconds` is an allowance. CPU progress is one audited unit. GPU progress counts committed rows. Missing forecasts mean unknown. Avoid a tight polling loop. The workstation can continue without an open conversation.

## Registered investigations

Use the current `get_pipeline.cpu_templates` for CPU grants, science revisions and engine digests. Check enabled GPU routes through `list_capabilities` and grants with `autonomous_followup` through `research_resume`. These permissions can expire. Never substitute a different study when a route is unavailable.

| Template | Parameters and scientific scope |
| --- | --- |
| `duet.vector4.panel.v1` | Native GPU matched survival, owner-approved vector4 arms and budgets. Exploratory repeated historical cohort only. No fresh-founder or confirmatory replication. |
| `duet.d4.pilot.v1` | CPU four-arm ecology replay with numeric `origin` 1130115396 or 1130100413. |
| `duet.eimf.mixed.v1` | CPU `{}` replays the Investigator's archived mixed behavioral draw. Retrospective evidence only. |
| `duet.lifetime.feedback.v1` | CPU `{}` runs the registered single-origin feedback demo with sham, scrambled and fixed controls. |
| `duet.lifetime.history.v1` | CPU archived memory audit with string `stock` of `8`, `16`, `32`, `64` or `abundant`. |

For a new design, first schedule the smallest scientifically appropriate calibration under a separate explicit budget. Do not count a pilot as independent confirmation. An inconclusive response, extinction or insufficient exposure can be a valid completed study. These tests do not establish learning or intelligence. No arbitrary commands, paths or model calls are accepted by the scheduler.

## Add, change and review

Replace placeholders with values from the same authorized connection. Set `expected_revision` to the current **queue** revision and generate a fresh request ID for each decision. A CPU submission to `edit_pipeline` looks like this.

```json
{
  "action": "append", "request_id": "d4-pilot-example-0001",
  "expected_revision": 12, "reason": "Recheck the pilot before expanding ecology",
  "entries": [{
    "source_revision": "<pipeline source_revision>", "grant_id": "<D4 grant_id>",
    "review_after": true,
    "proposal": {
      "template": "duet.d4.pilot.v1", "engine_sha256": "<D4 engine_sha256>",
      "parameters": {"origin": 1130115396}, "budget": {"max_elapsed_seconds": 300},
      "question": "Does the recorded pilot still go extinct in every arm?",
      "hypothesis": "This founder fails under all four registered environments.",
      "alternative": "An intervention rescues it.",
      "prediction": "All four arms end extinct.",
      "falsifier": "At least one arm retains survivors at its endpoint."
    }
  }]
}
```

A bounded native example uses the same envelope. Insert this entry only if the exact route, cohort and budgets are authorized. The commissioned adapter accepts only `exploratory` with both parent fields null, at most 8,192 historical founders, batch width at most 128, and the 57,600 + 14,400 absolute tick spans shown below. Both GPU and elapsed budgets must allow at least 120 seconds. Reserve at least 4 GiB for artifacts. The generic schema also describes other design roles. The installed GPU route rejects `replication`. Use `depends_on` and a recorded comparison question for matched validation replays. An independent replication needs a separately admitted fresh allocation.

```json
{
  "source_revision": "<pipeline source_revision>", "grant_id": "<native grant_id>",
  "review_after": true,
  "proposal": {
    "template": "duet.vector4.panel.v1", "engine_sha256": "<enabled GPU engine_sha256>",
    "question_id": "copy-pilot-1", "question": "Does copying improve final survival?",
    "hypothesis": "Copying improves survival relative to blank.",
    "alternative": "Both modes survive equally often.",
    "prediction": "More copy-only than blank-only survivors.",
    "falsifier": "Copy-only survivors do not outnumber blank-only survivors.",
    "design_role": "exploratory", "analysis_id": "duet.matched_survival.v1",
    "parent_job_id": null, "parent_snapshot_id": null,
    "parameters": {"founders": 8, "fields_per_founder": 1, "control_arm": "blank",
      "arms": [{"arm_id":"blank","mode":0,"law":0,"intervention":0},
               {"arm_id":"copy","mode":1,"law":0,"intervention":0}],
      "prefix_ticks": 57600, "challenge_ticks": 14400, "max_batch_width": 128},
    "budget": {"max_logical_world_ticks":1152000,"max_gpu_seconds":300,
               "max_elapsed_seconds":300,"max_artifact_bytes":4294967296}
  }
}
```

For campaigns, pause and append up to 16 entries per edit, 64 waiting in total. Record the returned IDs. Use `depends_on` for an existing prerequisite item. Optional `min_positive_pairs` compares the first verified matched contrast. A miss skips the child. Contradictions or missing evidence hold dispatch. Use `review_after:true` for other decisions. Only unrelated work explicitly marked `independent:true` can overlap a busy lane or pass scientific review. An operator pause blocks both lanes. For a validation replay, identify the earlier item and its digest in the study rationale. Preserve the controls, allocation and engine revision. Queue order alone carries no parentage.

```json
{"action":"move","item_id":"<waiting ID>","position":0,"expected_revision":14,"request_id":"prioritize-pilot-001","reason":"Run pilot first"}
```

Use `replace` with `item_id` and one new entry, `remove` with `item_id`, or `clear` to withdraw all waiting work. Send `pause` or `resume` with just the common request fields. Review results and re-read the queue before resuming. Waiting edits preserve admitted jobs. A lost response calls for an identical retry including ID and revision. For a stale revision, reconcile the queue before making a new decision. For a source change, review and replace old waiting proposals. For an interrupted native job, preserve its assignment and consult [recovery](README.md). Never silently resubmit it.

## Live operation index

| Purpose | Operations |
| --- | --- |
| Recover and observe | `research_resume`, `research_status`, `list_capabilities`, `poll_events` |
| Manage the queue | `get_pipeline`, `get_pipeline_item`, `edit_pipeline` |
| Request scope | `request_grant`, `get_grant_request` |
| Inspect or submit a standalone panel | `preflight_experiment`, `get_plan`, `submit_experiment` |
| Check admitted work | `list_jobs`, `get_job`, `control_job`, `get_command` |
| Examine approved evidence | `get_summary`, `run_analysis`, `list_artifacts`, `get_artifact`, `read_artifact_chunk`, `renew_summary_artifact` |

## Commissioning scope

Two short live sequences on 29 December 2026 exercised the GPU route and all four CPU templates through the relay. The final sequence verified restart identity, review, remote resume, concurrent independent work and conditional skipping. A fresh client discovered the operations from the served contract, recovered evidence and replayed an old edit without duplication. A real ChatGPT conversation must still verify the attached Action. The commissioning exercises establish short-run behavior. Multi-day endurance and formal scientific qualification remain open.

The live contract combines the public pipeline and the commissioned workstation adapter. A public checkout alone cannot run native studies. On authentication failure check the configured connection and scopes. On relay failure retry reads after reconnecting, then reconcile any pending receipt. Never send a second submission via a different route to work around an uncertain acknowledgement.
