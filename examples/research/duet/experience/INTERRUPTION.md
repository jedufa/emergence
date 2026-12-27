# CPU restart record for 27 December 2026

The CPU executor lost its connection at about 14:30 UTC. Nine workers
had been sharing the studies across active phases. The workspace reported
offline after the reconnection timeout. A memory error preceded the
disconnection during another operation, but the cause is unknown.
The GPU remained stopped. No production changes were made.

The following counts are last observed progress, not the contents of
an independently recovered archive. **Do not score these as completed
panels.** The state of local temporary files is unknown. A fresh machine
can regenerate the assigned histories from the committed sources.

| Study | Last observed progress before disconnection | What is recoverable from Git |
| --- | --- | --- |
| [Spare rows](duplication/PLAN.md) | At least 192 of 576 individual histories in the first 192 of 512 assigned triplets | [Corrected keys](duplication/AMENDMENT.md), driver and analysis. No new panel CSV archived |
| [First changed choice](duplication/activation/PLAN.md) | A trace build was attempted. No verified run | Plan only |
| [Linkage](linkage/PLAN.md) | At least 122 of 243 entrants. One original and three fresh survival disagreements noted in this incomplete prefix | Full protocol, simulation and analysis. [Packet follow-up](linkage/pivot/PLAN.md) still open |
| [Conditional memory](natural_ties/PLAN.md) | All 19 measurements and at least 14 origins in test progress logs | All [measurements](natural_ties/measurement/profiles.csv), 532 historical windows and [predictions](natural_ties/measurement/forecast.csv). Test futures unverified. [Matched exposure](natural_ties/matched/PLAN.md) also open |
| [Price transfer](headroom/from_birth/transfer/PLAN.md) | At least 63 cheaper histories. Challenge outcomes were not read | Protocol, driver, analysis, [replay instructions](headroom/from_birth/transfer/REPLAY.md) and [crossover](headroom/from_birth/transfer/switch/PLAN.md). No new forecasts sealed |

For spare rows the first preflight rejected a repeated key before
opening any result file. The corrected assignment passed checks against
8,126 earlier and concurrent keys or identifiers, including the historical
panel lists. A blank smoke replay on 3860000059 matched the archived
source digest 17356106ff040e0f1e0935aaac2265ff2424b2f38518b99423c2f5fafdb98410.
The pilot on this same old key ended with 512 agents in copy and none
in blank or random. Mark withdrawal in copy also ended with 512. This
isolated observation is outside the assigned sample and its raw outputs
were local. It does not show a benefit.

## Restart without double-counting

Use a fresh output directory for each rerun. If original progress files
are recovered, keep them and compare the overlapping assigned rows to
the new output. Never treat a retry as another independent start. Keep
the original forecasts fixed. Preserve technical failures, zero entrants,
exceptions and unsuccessful directions. Save small completed batches
early and build serially on a memory-constrained host. Source and
observation files are sufficient to reanalyze completed measurements.
The 243 native frames can be rebuilt with the
[earlier replay procedure](origin_link/no_new/REPLAY.md).

For the complete spare-row assignment, from the repository root use

```bash
d=examples/research/duet/experience/duplication
python3 -BS "$d/run.py" panel.csv --jobs 4
python3 -BS "$d/analyze.py" --data rebuilt --record panel.csv
python3 -BS "$d/analyze.py" --data rebuilt
```

The study still requires the alternate-build controls in its plan.
The release validation command could not collect with the default
Python environment missing pytest and then Torch. CPU-only Torch and
pytest were found in another Python environment, but that import
process terminated with exit 137 after reporting versions. No full
release validation is claimed. The previous branch's continuation
and history checks had passed at 225d569 before new work began.
