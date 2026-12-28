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

- Start a research session with `assist resume`. Use `--topic` or restore
  a private checkpoint to narrow the handoff.
- Use `evidence` to find findings and caveats, then `evidence --read FILE:LINE`
  to check the source. Use `code explain` or `code impact` before broad searches.
- Treat CPU and GPU as peer research tracks. Follow the [shared lifecycle](docs/release/CPU_GPU_RESEARCH_TRACKS.md); review both tracks on restart and record independent readiness and priorities. Use `assist tracks` for a joint status report. Never silently substitute one backend for the other.
- Use `experiment` for matched assignments, `analyze` for supported results,
  `watch` for campaign or autopilot status and `diagnose` for discrepancies.
- Use `regress --changed REF --plan` to select checks, then run them.
  Use `release` for source validation and authorized publication.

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

Read the primary evidence when interpreting science, investigating a failure,
or resolving omissions or contradictions. Use the underlying tools for
unsupported cases. Keep existing audits, required tests, reservations and
privacy rules in force. A summary grants no permission to launch work,
contact a provider or publish data.
