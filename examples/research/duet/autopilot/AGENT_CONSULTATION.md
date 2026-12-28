# Duet scientific autopilot • Agent consultation and campaign design

**Architecture · 28 December 2026 · CPU research only**

[Run the implemented supervisor](consult/README.md) or [inspect the pilot results](consult/PILOT.md). The first release implements the survey and mechanism loop below. **Agent triggering is opt-in on each invocation.** Missing or failed consultation leaves the scheduled CPU campaign intact. The implementation guide specifies supported providers and remaining limits. Broader pressure schedules and comparative scientific qualification remain future work.

One useful test of this design is whether a scientist can go away for a week and return to a clear account of what the system learned, which explanations failed, what it spent and what remains uncertain. The agent may be present for only a few minutes of that week.

The [shared CPU/GPU research lifecycle](../../../../docs/release/CPU_GPU_RESEARCH_TRACKS.md) applies the same opt-in and deterministic fallback policy to both routes. The implemented proposal compiler is CPU-only; automatic GPU consultation must not be enabled without a typed GPU compiler, admission, budget enforcement and demonstrated end-to-end use.

## Scientific purpose

Explore how changing pressures, their order and duration, and mutation mechanisms affect what simulated populations can do. We do not yet have a defensible definition of higher intelligence. Keep that question open. A population surviving longer, an unfamiliar signature or a rare birth can motivate an experiment. None earns an intelligence score or changes reproductive fitness.

The immediate objectives are to reduce the amount of raw data an agent must read, generate experiments beyond the initial schedule, and test competing explanations on genuinely new evidence. Save negative results. Preserve enough untouched exploration to discover phenomena the current detectors overlook.

## A complete example

Imagine a [mechanism study](mechanism/study.py) finding a sensitive output outside the known classes. Removing it changes survival in the original environment. The two alternate food fields give mixed results. The study has exhausted its planned branches.

1. The manager checks the audit, compares prior cases and groups similar unresolved observations. It asks whether the effect depends on a particular food field or recurs in independent populations.
2. A fresh agent sees the counts, controls, exceptions and current experimental menu. It can inspect a few relevant records. It proposes repeating the field comparison on the same founders and independently screening new founders. These answer different questions.
3. The manager reserves an unused field index and disjoint founder range. It freezes the prediction and analysis before running. The agent exits. Other surveys continue throughout.
4. The CPU runner repeats the existing protocol, including its selection rule. A new field may test a different signature. Count only matching signatures with informative controls for the specific replication question. Report every exclusion. If none qualify, record insufficient evidence.
5. A repeated effect in one lineage supports a local mechanism. A corresponding result in new founders warrants a broader test. A reversal prompts a context question. A failed replay opens an engineering incident. No outcome automatically establishes intelligence.

This is an illustrative decision path. The current [autopilot](README.md) runs bounded studies offline. The optional supervisor adds a broker, a bounded cross-study planner and memory in the output directory.

## System boundary

Keep the existing commands usable without credentials, network access or an agent installation. Add an optional local Python supervisor beside the CPU studies, with a separate worker process for consultations. Keep runtime data outside the checkout. Use a single local SQLite writer for coordination and immutable files for evidence. No service is required on a phone.

| Component | Reads | Owns and produces |
| --- | --- | --- |
| Evidence reader | Completed study outputs and matching audit | Versioned observations, hashes, denominators, missingness and evidence handles |
| Research manager | Observations, prior tests, open questions, budgets | Priorities, automatic follow-ups, requests and decisions to stop |
| Consultation broker | Frozen request and local provider policy | Leases, process lifecycle, progress, final response and measured usage |
| Plan compiler | Typed proposal and versioned capability catalogue | Validated experiment graph, resource reservation and frozen analysis |
| CPU executor | Accepted graph only | Study directories, native observations, audit receipts and actual costs |
| Evaluator and memory | Audited results and frozen predictions | Comparisons, conflicting findings, next questions and searchable history |

The agent can recommend experiments. Only the compiler can construct a runnable plan. Only the executor can start a study. The broker cannot write to the engine, experiment registry, journals or evidence store.

## When to ask for help

On every successful audit, extract observations and run the cheap existing controls first. Check unfinished work and deadlines once per minute. Initial policy values below are adjustable engineering defaults.

- **Immediate investigation** when an audited result contradicts a registered prediction with informative controls, or a mechanism question remains after all applicable branches. Rule output from [mechanism/rules.py](mechanism/rules.py) is a useful first input.
- **Batch** related anomalies by question, intervention, engine version and cohort. Escalate after recurrence in two independent founders or when a single case survives the available controls and has no supported next test.
- **Review stagnation** after three completed campaigns with no resolved question or newly distinguishable explanation. Include an unbiased sample of ordinary and extinct worlds. Ask what the measurement process could be missing.
- **Do not consult** for a corrupt record, missing executable or failed audit. Quarantine the affected branch and continue unrelated work. Do not spend a consultation on a question already answered under equivalent conditions.

Run at most one active request per question fingerprint. Reopen on materially new evidence or a changed capability, with a recorded reason. Give priority to contradictions, then unresolved replicated effects, then exploratory reviews. Reserve 20% of simulation capacity for independent surveys and randomly sampled low-ranked cases. Log skipped cases so detector bias can be measured.

## How to launch a scientist

Two useful patterns from existing host applications are a durable message ID with cursor-based progress and a short-lived CLI worker separated from a lightweight router. Keep those patterns. Do not depend on a mobile bridge, its user conversations or its permission settings.

Define an adapter with `probe()`, `start(request, lease)`, `events(after_seq)`, `cancel(attempt_id)` and `collect(attempt_id)`. Probe availability, allowed model, authentication mode, isolation and tested output dialect before accepting work. A local configuration maps a named profile to an approved executable or endpoint and limits. The model cannot select credentials or change profiles.

| Profile | Launch and completion |
| --- | --- |
| Codex CLI | Resolve the configured local binary. Start a fresh `codex exec --json` process with prompt on stdin and a read-only execution policy. Capture the thread ID from `thread.started`. Buffer completed agent messages until successful turn completion and process exit. Parse only the final answer. |
| AGY CLI | Resolve the local binary and model. Use one-shot print mode with `--output-format stream-json` and bounded `--print-timeout`. Require a successful terminal result and exit. Protect prompt contents from process listings or disable the profile if that cannot be done. Leave any shared server running. |
| Local model | Use an explicitly configured local endpoint with a fixed model, structured output if available, bounded context and cancellation. The manager supplies evidence excerpts. No shell is needed. |
| External signed-in session | A separately configured bridge may exchange the same request and response files. Require verified correlation, timeout and final-answer extraction before unattended use. Manual import follows the same validation path. |

A signed-in Codex CLI and a ChatGPT conversation are separate integrations. Never assume one authenticates the other. Start with one explicitly enabled profile. Disable paid fallback and external evidence transfer by default. If no approved profile works, queue the request and keep ordinary studies running.

Launch using argument arrays in a fresh restricted working directory. Mount only the approved evidence projection read-only. Restrict network access to the configured provider if needed. No inherited repository write access, unrestricted tools, permission bypasses or secrets in the dossier. Treat evidence text as data. Use a dedicated process group, drain both streams with size limits, retain sanitized status events and discard intermediate reasoning. On cancellation signal the owned group, wait ten seconds, then terminate remaining owned processes. Never kill a shared service. A resumed conversation is allowed only for the same unchanged request with a verified session binding.

## The exchange contract

Use UTF-8 JSON with a schema version. Reject duplicate keys, unknown fields, nonfinite numbers, excessive nesting and responses over 64 KiB. Canonicalize using sorted keys and compact separators. Hash exact canonical bytes with SHA-256. Store hashes separately from the objects they bind.

**Request v1** includes request ID, question ID, parent campaign IDs, evidence snapshot hash, engine and policy fingerprints, question, competing explanations, previous attempts, cohort counts, control results, uncertainty, allowed template versions, remaining resources, deadline and evidence handles. The broker adds an attempt ID for delivery. Target 4,000 input tokens initially. Allow up to three additional evidence reads by opaque handle within an 8,000-token total evidence budget. Serve approved records with offsets and hashes. Never expose a filesystem browser, hidden outcomes or the entire conversation.

**Response v1** echoes request ID, attempt ID and snapshot hash. Exactly one action is permitted. The following example uses illustrative identifiers and a shortened digest for readability.

```json
{
  "version": 1,
  "request_id": "q17",
  "attempt_id": "q17-a1",
  "snapshot_sha256": "<64 lowercase hex characters>",
  "action": "propose",
  "evidence": ["obs17", "control4"],
  "hypothesis": "The same signature affects survival across food fields.",
  "alternative": "The effect depends on one food field.",
  "experiments": [
    {"id": "a", "template": "mechanism.v1", "source": "survey17", "fields": "unused"},
    {"id": "b", "template": "survey.v1", "founders": 128, "range": "unused"},
    {"id": "c", "template": "mechanism.v1", "source": "b", "fields": "unused"}
  ],
  "analysis": "matched_removal.v1",
  "prediction": "Removal loses survival on both eligible fields.",
  "falsifier": "An informative matched field retains survival after removal."
}
```

For `propose`, require all fields shown. Bound the list to eight experiments. For `request_evidence`, replace the hypothesis through falsifier fields with required handles and reason. For `abstain` or `request_capability`, use a reason and a description of missing evidence or functionality instead. All actions require the common envelope and evidence references. A capability request creates a design backlog entry. It grants no right to change code.

## From proposal to campaign

The registry binds every template to an input schema, prerequisites, source fingerprints, cost estimator, trusted command builder, audit command and result reader. Start with two templates.

- `survey.v1` maps to [prospect.survey](prospect/survey.py). The manager supplies the output directory, unused first index, count and jobs. Enforce the engine range and a smaller operator cap. Record all starts, including pre-challenge extinctions.
- `mechanism.v1` maps to [mechanism.study](mechanism/study.py). Require an audited survey. Allocate an unused index in 0–999 and check both derived field keys against the full allocation ledger. Retain the native selection of up to eight origins and its journal allowance of 20 units per selected origin. An empty selection is uninformative. Never silently substitute an easier case.

Resolve prior survey handles and graph dependencies, reject cycles, and verify that the requested analysis can be computed. Reject arbitrary flags, paths, commands, patches and unregistered metrics. Freeze the graph, controls, stopping rules, cohort partition, aggregation and predictions before exposing new outcomes. Reserve worst-case cost for all nodes atomically. If a node fails its audit, block descendants. Run independent nodes concurrently within the shared worker limit. Re-run each study with its matching `--audit` arguments before publishing its results.

For the proposed `matched_removal.v1` evaluator, bind the target signature from the cited observation before scheduling. Require a matching signature, surviving intact control, valid trajectory checks and an actual score change on removal. Report informative fields, survival losses and reversals per origin. A surviving removal contradicts the stated strict prediction. Two informative losses in the same origin support local repeatability. Fewer than two without a contradiction leave the prediction unresolved. Summarize new origins separately and show selection rates over all founders. This is exploratory evidence. If the existing protocol never tests the required signature twice, request a targeted protocol instead of relabelling another test.

### Expanding the search

Later introduce a reviewed schedule template for pressure type, onset, duration, recovery interval, mutation operator and rate. Accept only parameters the pinned engine actually supports. First compare baseline, each factor alone, their combination and reversed order on matched founder sets. Hold total exposure constant when testing order. Register outcomes and a fresh replication cohort in advance. Branch promising schedules under fixed budgets and retain random exploration. Route missing controls or new mutation semantics to engineering. Keep the [GPU route](../../../../GPU_AGENT.md) separate.

## Continuity, cost and failure handling

Persist `questions`, `requests`, `attempts`, `events`, `plans`, `allocations`, `runs`, `claims` and `evidence` in the local coordinator database. A monotonically increasing event sequence supports reconnects. Write evidence to temporary files, verify hashes and atomically rename before referencing it. Keep one writer per [study journal](reliability/README.md). Never hold its lock during an agent call.

1. Insert the frozen request and queue event in one transaction. Claim it with an expiring lease and increasing generation number. Heartbeat every 30 seconds. After 120 seconds without renewal, reconcile the worker and any final receipt before assigning a new attempt.
2. Persist the final reply before validation. Only the current generation can submit. Ignore duplicates, quarantine stale or conflicting replies and record why. A unique accepted plan per request plus unique node execution keys prevents double scheduling.
3. Commit the plan, reservations and runnable queue together. After a crash reconcile each node with its journal and audit existing results before resuming the identical design. Physical work may repeat. Account for it even if the logical result already exists.
4. Close with a verified outcome, an explicit unresolved question, a capability request or a failure reason. Pause stops new launches. Cancel revokes leases and stops owned workers. Preserve partial data for audit.

Initial limits per host are one consultation at a time, 30 minutes per request including retries, four consultations per rolling day and two automatic consultation generations per question. Permit one retry for transient failure or invalid formatting within the original limits. Back off on quota failures. Never retry a refusal or an unsupported capability automatically. Simulation jobs, wall time, free disk reserve and daily compute ceiling come from operator configuration. Refuse new jobs with unknown cost bounds. Journal units and real CPU time are separate budgets. Disable consultation independently of CPU execution.

## What the next agent inherits

Store each claim with question, tested prediction, rival explanation, intervention, engine version, sample unit, counts, exclusions, result, scope and links to immutable evidence. Link supporting, conflicting and superseding results. Never overwrite a failed prediction. Distinguish an agent suggestion, a single observation, a replicated local effect and independent replication. Preserve the denominator for every comparison. Keep discovery and confirmation data separate, following the [masked replay precedent](routing/README.md).

Retrieve by mechanism, intervention, engine and cohort before asking again. Include the strongest contradiction, earlier null tests and unresolved assumptions. A new model receives this short history even if the original provider is gone. Store sufficient inputs to replay the accepted plan without calling a model. Do not promise identical model reasoning.

The operator view should show the active question, why it was raised, current provider and deadline, pending and rejected plans, CPU and consultation spend, last audit and the next automatic action. A weekly summary should explain what changed, what failed and which conclusions still depend on a single world.

## Implementation and evidence of usefulness

1. **Observe only.** Replay completed CPU studies. Compare escalations with manual review of flagged and randomly sampled unflagged cases. Verify that changing hidden outcomes cannot alter a request.
2. **Exercise the contract.** Use recorded replies to test invalid fields, stale leases, stream interruption, duplicate completion, quota exhaustion, cancellation and crashes at each reservation boundary. Require zero unauthorized executions and at most one accepted graph per request.
3. **Run one real closed loop.** Enable a single configured CLI. Start from an audited unresolved question. Capture a live proposal, run a previously unscheduled CPU comparison, audit it and retrieve its result in a fresh session. Restart mid-run. Require identical scientific outputs on replay without the agent, complete cost accounting and zero duplicate accepted results. A null result is valid.
4. **Measure added value.** Compare current autopilot alone, consultation with a compact dossier and agent review of raw evidence on matched development cases and equal simulation budgets. Then repeat on fresh founders. Report input and output tokens including retries, agent minutes, CPU ticks, missed cases, invalid proposals, independently replicated findings and resolved questions per compute hour. Mark unavailable token counts unknown. Use blinded review against frozen predictions. Report uncertainty and zero-result campaigns.
5. **Expand only after use.** A provisional target is at least 50% lower median input tokens than raw review without losing any prespecified critical control in the test set. Check whether consultation improves useful resolutions over the unassisted baseline. If the comparison is inconclusive, retain opt-in status and investigate misses before expanding authority. Demonstrate realistic use before any formal qualification.

The first delivery should prove the full journey from one unanswered question to one audited, newly designed experiment. A working agent launcher alone does not meet that goal.
