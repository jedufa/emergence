# Science continuity — 28 December 2026

Consolidation preserves original Git commit identities and merges the complete
published histories, without squashing, rebasing or rewriting any scientific
commit. The following references can be recovered by their immutable commit IDs
even after the development branch names are retired.

| Original branch | Original head |
| --- | --- |
| main | `bd6d13b2018ae8cbb1d69e089bf7a58a6c2f9eef` |
| codex/emergence-engine-repairs-20261227 | `9630c297523735182785441be1776472a133b998` |
| codex/duet-final-optimization | `01c1711957de80642abbe95d0b4e9f46fb2bb135` |
| codex/duet-vector4-production | `9e924d2d3e28757834f9b709c37b2f2b0b6a662b` |
| codex/duet-scientific-autopilot-20261228 | `8565cc626cabba915fbfbf64a19c01b2a29a77d2` |
| chore/github-sponsors-20261014 | `7a8173a0d3f8f0ba3158484096ed58bb0853089b` |

## Scientific evidence and restart points

- [Archived results](../../archived-results/README.md) remain part of the public
  source archive.
- [Inheritance studies](../../examples/research/duet/experience/INHERITANCE_STUDIES.md),
  the [protocol receipts](../../examples/research/duet/experience/MEMORY_PROTOCOLS.csv)
  and [audit](../../examples/research/duet/experience/MEMORY_AUDIT.md)
  retain the prior CPU research.
- [GPU controls](../../examples/research/duet/experience/cuda/archive.json),
  [checks](../../examples/research/duet/experience/cuda/CHECKS.md) and
  [promotion evidence](../../examples/research/duet/experience/cuda/PROMOTION.md)
  retain the Duet GPU validation record. In the actual full replay, all 425,984
  results (87 batches; 43 columns) matched the original operator-reported
  byte-for-byte result; the returned digest and input accounting were audited.
  Active-batch speedup was 26.28x; executed ticks fell from 5,887,247,589 to
  1,477,819,047 with identical logical work.
- [Scientific autopilot](../../examples/research/duet/autopilot/README.md)
  retains the separate CPU observation and experiment tools, protocols and
  calibration. It is not a GPU dispatcher.
- Raw campaign rows, original replay outputs, failed diagnostic artifacts
  and profiler evidence stay in the operator's private storage and previously
  returned evidence packages. No raw-data migration or deletion is part of
  this source consolidation.

## Future campaigns

For supported W32 Duet configurations on compute capability 7.5, use the
terrain-corrected vector4 production entry point described in
[GPU_AGENT.md](../../GPU_AGENT.md). The measured executable already passed
the full production replay, but the new controller adapter still needs its
512-world real GPU rehearsal before a new campaign. Other GPU science routes
retain their existing contracts. Do not assign new evidence to an old source
revision or change an active campaign's source, assignments or receipts.

## Public source privacy

The owner approved an exact historical commit-identity exception for the
342 commits already publicly reachable at the recorded branch heads. No
history is rewritten and no email address is reproduced in this record.
The public-source gate still rejects non-private author or committer
identities on every other commit and checks all historical source blobs.
The older already-reviewed inert schema identifier remains an exact
historical-only content exception. The source manifest is regenerated after
consolidation.
