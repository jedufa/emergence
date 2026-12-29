# CPU and GPU: peer scientific tracks

**Effective from the consolidated main branch, 28 December 2026.**

Use the [research roadmap](../../ROADMAP.md#start-here) for the long-term
objective and measurable milestones on both tracks. Record each track's
evidence and unresolved limits separately in the [handoff](../../CHATGPT_HANDOFF.md).

The project has one scientific objective and two execution tracks. CPU work
is not merely preparation for GPU work, and GPU work is not merely validation
of CPU work. Both may discover, challenge, reproduce and explain phenomena.
Neither receives an automatic priority or an authority over the other.

## Shared W32 D2 preview

Use the [shared request and native comparison guide](../../examples/research/duet/shared/README.md)
from a source checkout or source distribution. The wheel excludes research
examples. The real CUDA route needs the commissioned workstation adapter.
The [EIMF instrument and Investigator](../../examples/research/duet/eimf/D2.md)
consume the same assigned histories on either admitted local route.
Gateway commissioning has advanced beyond the historical snapshot below.
Consult the [live operating guide](../../examples/research/duet/autopilot/gateway/CHATGPT.md).
The vector4 grant does not include D2.

## Shared research lifecycle

| Step | Requirement on both tracks |
| --- | --- |
| Select | Maintain one research question/backlog; consider both routes at every session restart. Record the next worthwhile experiment, readiness, and blocker for each. |
| Design | Declare hypothesis, controls, endpoints, assignment identities, founder/field independence, mutation and pressure timing, stopping rules, and budget before execution. Use the same specification and comparison where supported. |
| Admit | Pin exact source, backend and configuration; check support, resource capacity, non-overlapping identities and immutable inputs. Require route-specific acceptance/rehearsal. |
| Run | Retain assignments, failures, checkpoints, receipts, budgets and source identity. Resume only from compatible retained state. Report progress and interruptions independently. |
| Audit | Account for every assignment, audit outputs offline, preserve null results and contradictions; distinguish observation, replication and causal intervention. |
| Interpret | Use comparable denominators and predeclared tests; treat different models, seeds, fields and implementations as distinct populations unless the comparison is justified. Never equate throughput with scientific importance. |
| Follow up | Rank research value, scientific uncertainty, capability and actual resource availability. Record the route and why; consider a matched independent test on the other route when meaningful. |

Choose the better supported and more informative route for each experiment.
Equal treatment does not prescribe equal compute hours, number of worlds,
or simultaneous execution. A blocked GPU run must not block ready CPU work,
and vice versa. A failed or unavailable backend must never silently become
an execution on the other backend. Any alternate plan has its own identity,
declared design and explicit admission.

## Common entry points

From a consolidated checkout:

- `python3 -BS -m tools.eiel assist resume` — restart context and next priorities.
- `python3 -BS -m tools.eiel assist tracks --cpu CPU_ROOT --gpu GPU_ROOT` —
  read both tracks together (repeat either flag for multiple roots). Missing
  routes are shown explicitly; failures reading one root do not hide the rest.
- `assist experiment` and `assist analyze` — shared supported plan and paired
  analysis tools. Inspect their help and preserve native route constraints.
- `assist watch` — detailed individual native status. Audit using the
  respective route's documented offline tool.

The shared status output preserves the native progress unit and report.
Status is not an audit or proof of a running worker. No agent or remote
connection is launched by these commands. On different machines, collect the
same report on each host and retain its source identity alongside evidence.

## Execution and consultation boundaries

| Capability | CPU | GPU |
| --- | --- | --- |
| Scientific design, priority, evidence and publication | Shared requirements | Shared requirements |
| Planning and paired analysis | Supported native CPU specifications | Supported native CUDA specifications |
| Execution | Birth investigator, paired campaigns, series, consultation supervisor, other documented CPU studies | Admitted vector4 production and overnight schedules |
| Native status and audit | Existing CPU status/receipts and offline auditors | Existing GPU status/locks and offline auditors |
| Agent consultation | Implemented, opt-in, bounded, validated proposals and deterministic fallback | Same policy; automatic proposal compilation/dispatch not yet implemented |
| Remote gateway | Local Assist workflow | Read-only native history and fixture submission. Native admission disabled. |

When consultation is enabled, it advises and never owns admission,
scheduling or evidence. On timeout, unavailable provider, bad response or
rejected proposal, retain the reason and continue the independent approved
deterministic plan within budget. Do not retry endlessly, manufacture a
finding or start an unadmitted experiment. When disabled, the ordinary
route works without external agents. GPU automatic consultation requires
a typed proposal compiler, GPU admission and budget integration, and
representative end-to-end testing before it can be enabled. Existing
scientific agents may still review audited GPU results directly.

Preserve engine differences: supported W32 vector4 CUDA is not the entirety
of CPU research, and CPU investigative mechanisms are not assumed to be
available on CUDA. Only claim cross-backend equivalence for specifically
validated configurations; consult the native operator and research guides.
The GPU-only requirement in the historical GPU operator brief governs
that machine's execution, not the research project's global priorities.

## Current restart

- CPU: independently test usable delays against ordinary and paid-sham
  controls with matched fresh founders under both sensory conditions.
  Preserve the failed energy-only replication and signed exception.
- GPU: independently pursue the existing supported overnight design once
  identifier collisions are resolved and actual device admission succeeds.
  Use the existing production rehearsal and pinned scope; do not extend
  the CUDA model merely to force CPU/GPU symmetry.

See [current handoff](../../CHATGPT_HANDOFF.md), [GPU operator guide](../../GPU_AGENT.md)
and [Autopilot](../../examples/research/duet/autopilot/README.md).
No new simulation or provider consultation is authorized by this policy.
