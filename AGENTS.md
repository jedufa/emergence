# Working in Emergence

The goal is to evolve adaptive intelligence in days with progressively less
hand-designed guidance, eventually testing an evolved controller in hardware.
Read [the roadmap's starting point](ROADMAP.md#start-here) and the relevant
milestone when choosing work. Keep this link visible in future handoffs.
Preserve unselected histories. Memory, survival and throughput alone cannot
establish intelligence. Hardware work is deferred.

Use `python3 -BS -m tools.eiel assist` from the repository root whenever it
covers the task. This is the default way to reduce token use. Start with
the smallest useful response, keep raw evidence on disk and expand only
the relevant records. See [commands and measurements](tools/assist/README.md).

- Start with `assist resume` and `assist memory`. Save each response's
  private checkpoint outside the checkout with `--save FILE`. After the
  initial review use `resume --restore FILE --delta` and
  `memory --restore FILE` with their respective checkpoints. Keep a new
  checkpoint after reviewing changes. Resolve stale citations before use.
- Use `evidence` to find findings and caveats, then `evidence --read FILE:LINE`
  to check the source. Use `code explain` or `code impact` before broad searches.
  Use `code impact PATH --brief` first and `--why CONSUMER` for one path.
- Treat CPU and GPU as peer research tracks. Follow the [shared lifecycle](docs/release/CPU_GPU_RESEARCH_TRACKS.md); review both tracks on restart and record independent readiness and priorities. Use `assist tracks` for a joint status report. Never silently substitute one backend for the other.
- Use `experiment` for matched assignments, `analyze` for supported results,
  `watch` for campaign or autopilot status and `diagnose` for discrepancies.
- Use `power` for design sensitivity before opening outcomes. Use
  `investigate delay` for the six registered comparisons and
  `investigate signal` for the separate paired test. Use `investigate readings`
  or `investigate balance` for selected histories, `investigate switch`
  for phase changes, `investigate reversal` for D2 gap controls,
  `investigate inheritance` for D5 choice and payoff comparisons,
  `investigate routes` or
  `investigate forecast` for the entry analysis, `investigate birth ROOT`
  for birth cases and `investigate archive` for the GPU reference rows.
  Use `tracks --since SNAPSHOT` for repeated checks.
- Use `regress --changed REF --plan` to select checks, then run them.
  Use `--brief --logs DIR` to keep full logs outside the checkout.
  Use `release` for source validation and authorized publication. Require
  a saved `--receipt FILE` with brief revision checks.
- For optional private measurement, set `EIEL_ASSIST_METRICS` to an absolute
  file outside the checkout. Read `assist metrics` to see command costs.
  Counts of output bytes or tokens do not measure total agent usage.
  Use `evaluate FILE` for paired, independently reviewed private sessions.

**Autopilot: production use and continuous improvement.** Use the Autopilot
for suitable real CPU and GPU research wherever the route supports it. It is
a productive tool under active development over the coming months, not a finished
or fully qualified instrument. Agents should periodically spot-check its results,
especially new capabilities, surprising findings and consequential decisions,
against retained evidence or an independent check. When a defect is found, fix
it directly, add an appropriate regression check, validate and deploy the
correction through the normal safe release workflow, then resume the science.
Routine fixes need no separate escalation or extensive report. Preserve evidence,
record material corrections, and flag issues that invalidate results, compromise
safety or privacy, or cannot be fixed within the current authorization.

For remote investigations start with the [ChatGPT operating guide](examples/research/duet/autopilot/gateway/CHATGPT.md).
Inspect both active slots and recent verified evidence. Discover CPU routes through
`get_pipeline.cpu_templates` and GPU routes through `list_capabilities`. Include
the research question, alternatives, prediction, falsifier and decision criteria.
Reserve `independent` for work that can safely run through a review gate.

For authorized remote Duet work use the [gateway](examples/research/duet/autopilot/gateway/README.md)
and prefer `python -m examples.research.duet.autopilot.gateway.researcher overview`
for live readiness, `panel` for compact typed preflight and explicit-grant
submission, and `job` for results. Save an owner-only continuation and resume
with the same request IDs across interruptions; never silently re-submit
with a fresh ID. Use the client-only bundle where a full checkout is unavailable.
Inspect the current native admission flag before planning GPU submissions. Use approved immutable summaries for handoff
and retain the distinction between provisional progress, sealed reports and
native audit. If the [science pipeline](examples/research/duet/autopilot/gateway/PIPELINE.md)
is enabled, read `get_pipeline` before scheduling. For authorized unattended
work, submit the ordered proposals with one revision-checked `edit_pipeline`.
On a lost response retry the identical request. Review holds, recent changes
and the linked jobs before continuing. Queue edits affect waiting work only.

Read the primary evidence when interpreting science, investigating a failure,
or resolving omissions or contradictions. Use the underlying tools for
unsupported cases. Keep existing audits, required tests, reservations and
privacy rules in force. A summary grants no permission to launch work,
contact a provider or publish data.

**Public inventories and publication.** Emergence is an intentionally public,
open-source repository; this does not make private project context public.
Generate public file inventories from the reviewed Git tree or staged public
source set, using repository-relative paths only. Keep private workstation
paths, workspace and account identifiers, credentials, personal information,
private evidence locations and unreviewed artifacts out of publication data.
For a handoff, prefer a link to the existing public source manifest and a
commit identity over duplicating the full file list. Record separately approved
public artifacts by their reviewed names and hashes; keep owner-only locators
and custody records private. Follow [the public source boundary](docs/release/PUBLIC_SCOPE.md)
and the normal release validation workflow. Before publishing any ref, including
inbox and temporary branches, review its complete proposed history. Never use a
public Git ref to transport a ZIP or other private/opaque handoff archive;
use reviewed text source and owner-controlled artifact storage instead. An exact
historical review is not permission to publish another archive. If an approval review rejects a
publication, stop that publication, inspect and correct the underlying data,
rerun the checks and obtain any required approval before retrying. Do not
bypass approval, weaken privacy checks or treat this rule as blanket consent
for new disclosures.

**Verified revision identities in handovers.** Every handover, audit, research
report and continuation prompt must identify the exact source revision actually
examined. Before citing a GitHub commit as published, verify its full SHA against
`jedufa/emergence` on GitHub (or a freshly fetched authenticated remote), and
verify that it is reachable from the stated published branch or tag. Include the
full verified SHA and its GitHub commit link; distinguish the examined revision
from the current remote branch head if they differ. Do not equate local HEAD,
an abbreviated SHA, a checkpoint, or a proposed merge with published main.
Clearly label unpublished or inaccessible revisions **local-only / not verified
on GitHub**, and record dirty or uncommitted changes separately. Do not invent a
GitHub link for these revisions or imply remote reproducibility. If a local-only
revision is required, request an authorized source bundle or coordinate its
reviewed publication; otherwise continue on an explicitly verified published
revision and attribute findings only to the source actually examined. Never
publish private material merely to resolve a missing commit reference. Repeat
the remote verification at final handoff, especially after concurrent merges.
