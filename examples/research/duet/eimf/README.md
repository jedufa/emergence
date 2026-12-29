# EIMF 1.1 for Duet

**Can experience change a decision in a way that helps the organism?**
This offline implementation reconstructs original evidence, identifies
computational obstacles, makes experimental copies of archived controllers
and examines candidate responses. It has no route back into evolution.

[What the archive shows](REPORT.md) · [Detached T1 and T2 results](CHARACTERIZATION.md)
· [Revised design](DESIGN.md) · [Roadmap](../../../../ROADMAP.md#start-here)

## Historical investigation

**Did evolution already discover a useful rule and then lose it?**
[Retrospect](retrospect/README.md) searches historical births, including
children that never acted. It explains delayed choices on the original
Investigator draw and tests causal alternatives on detached copies.
Start with `python3 -BS -m examples.research.duet.eimf retrospect explain`.
For the full historical CPU replays, see the [compiler requirements and
search commands](retrospect/README.md#reconstruct-history).

The [latest historical findings](retrospect/FINDINGS.md) compare a tracker
with a frequently rediscovered rule that always vanished by the final census.
The [full CPU workflow](retrospect/BATCH.md) checks 13 records, including
a separate prospective test in new populations.

## Start here

Use Python 3.10 or later with the standard library from the repository root.
No service, simulation, build or GPU is needed. The first command combines
the archived studies. The second follows one of the most informative
individuals in the threshold investigation. The last reconstructs a small
mixed draw, including cases with no visible effect.

```sh
python3 -BS -m examples.research.duet.eimf report
python3 -BS -m examples.research.duet.eimf subject 1783272768
python3 -BS -m examples.research.duet.eimf investigate
```

For an interactive version, write the self-contained HTML to a new
local file outside the source checkout. Open it in a browser to compare
the five readouts, inspect any entrant, change the mutation budget or
expand a diagnostic stage. The viewer has no network access.

```sh
python3 -BS -m examples.research.duet.eimf explore > ../eimf-panel.html
```

### Three results worth investigating

* **Where behavior stops changing.** Among 126 CPU entrants, the private
  sign readout cannot shift the middle choice while preserving both
  anchors under matched current inputs, fixed weights and uninterrupted
  positive surviving updates. [The derivation](REALIZED.md) identifies
  the constraint in each individual. Current physiology and other tasks
  remain open.
* **What a different controller would need.** A constructed example
  succeeds. Its nearest solutions take three point edits, including two
  neutral steps. Replacing sign with magnitude on the historical entrants
  lets more differences reach the scores and fewer reach the winners.
  [The comparison](READOUT.md) gives both gains and losses.
* **Whether choices improve.** In [the detached lab](LAB.md), no entrant
  met the joint threshold screen. A positive first-probe contrast can come
  from unequal exposure and exhaustion. **Lifetime learning remains
  unresolved.** The same archives helped develop this instrument.

## Choose a question

All commands below follow `python3 -BS -m examples.research.duet.eimf`.
Use `--help` for options. Most readers provide Markdown by default and
`--json` for a canonical envelope with a SHA-256 digest. The envelope
detects changes relative to a trusted digest. It grants no authority.

| Question | Command | Interpretation |
|---|---|---|
| What appeared and disappeared? | `retrospect` | [Historical search](retrospect/README.md), [results](retrospect/RESEARCH.md) |
| What can we recover? | `history`, `gpu`, `inheritance` | [CPU evidence](HISTORY.md), [GPU evidence limits](GPU.md), [D5 transmission](INHERITANCE.md) |
| What blocks a particular response? | `diagnose`, `subject ORIGIN` | Twelve independent stages and case-specific reasons |
| Did the scores permit it? | `threshold --pairs --json`, `realized` | [Paired inputs](THRESHOLD.md) and [actual opportunities](REALIZED.md) |
| Could we relieve a constraint? | `readout`, `compensation` | [Magnitude](READOUT.md) and [direct interventions](COMPENSATION.md) |
| Could evolution get there? | `accessibility`, `selection` | [Construction and edits](ACCESSIBILITY.md), [conditional discovery](SELECTION.md) |
| Did informative feedback help? | `schedule ORIGIN`, `lab`, `attribute`, `characterize` | [Controlled and autonomous T1 and T2](LAB.md) |
| What deserves a second look? | `observation`, `investigate`, `discovery` | [Repeated observations](OBSERVATION.md), [review of the mixed draw](INVESTIGATE.md), [unexpected action sequences](DISCOVERY.md) |
| Can I use new evidence? | `captures FILE`, `stream FILE`, `review FILE` | [Raw W32 captures](CAPTURES.md) and [normalized waves](OBSERVATION.md) |
| How strong is a scoped finding? | `power --endpoints 20 --gap 0.1`, `lab-study`, `assess FILE`, `yield-bounds` | [Study design, missing outcomes and verdicts](EVIDENCE.md), [binary yields](YIELD.md) |
| How did the evidence change? | `profile`, `profile FILE` | [Time-specific capability registry](PROFILE.md) |

A minimal observation pipeline consumes checked-in evidence in chronological
order. It produces advisory JSON lines with review candidates and explicit
losses. Use a binary file or `-` for standard input. For new evidence, send
the raw panel to `review` for a detached investigation.

```sh
python3 -BS -m examples.research.duet.eimf stream-archive |
  python3 -BS -m examples.research.duet.eimf stream -
```

## What the boundary protects

The historical readers pin inputs from the public development source
`52e419e26791536ec307ab60bc8e47c72093d0b7`. Failures to reconstruct
the recorded inputs, choices, controls or membership stop the affected
reduction. External captures remain explicitly unverified. Keep copies,
stocks, family members, repeated schedules and device replays within
their origin when interpreting results. Repeated evidence never becomes
fresh confirmation.

Nothing in this package authorizes or schedules an experiment. The
instrument has no installed hook in the Autopilot or simulator. Living
assay admission, prospective replication, ecological establishment,
hardware equivalence and formal Qualification remain separate work.
