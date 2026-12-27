# Recovering and verifying the inheritance studies

This continuation started from public commit
`225d569b44def42ba4bca37244c06cf43184a5cb` on
`codex/emergence-engine-repairs-20261227`. All work here is on CPU
research drivers. The production simulator and GPU campaign were left
alone. The [earlier audit](CONTINUATION_AUDIT.md) retains its original
scope and exceptions.

## The evidence chain

1. Read the [protocol ledger](MEMORY_PROTOCOLS.csv). Each entry gives
   the public commit where the record first appeared, its byte count
   and SHA-256. The ledger records designs, the corrected founder
   series, sealed prediction tables and matched control receipts. It
   includes retrospective investigations. A design committed before a
   follow-up is not evidence that the underlying cases were unseen.
   Check the population and prior knowledge in that design.
2. The CPU host disconnected and the temporary working copy was lost.
   The [outage record](INTERRUPTION.md) is a snapshot from that period.
   Work continued on archived controller data. After restoring the
   session we recovered the source from Git, confirmed the complete
   tree at `1c3c6184`, and regenerated the assigned simulations from
   their existing protocols. The new observations replace incomplete
   attempts in analyses. Retrying a key adds no independent evidence.
3. Public history is linear. We retrieved the original public commit
   list back to the baseline. For the first 34 changes, reconstruction
   used the 111 changed research paths in that interval, the initial
   and corrected run script, and the recovered source tree. We rebuilt
   the ordered membership file and manifest at each stage. Both Git
   blob IDs matched the published versions at all 35 stages including
   the baseline. For later changes we regenerated manifests from the
   staged files, scanned changed content, checked public tree equality
   against each local commit, and advanced the branch only from the
   expected public parent. A local restoration commit was excluded.
4. The restored checkout lacks some earlier Git commit objects. We
   checked the available trees locally, the earlier public manifests
   by the reconstruction above, and ledger files directly at the
   public revisions. The commands below include two additional Git
   checks for a full public clone. No local restoration ID is required.

## Recompute the studies

Use a complete checkout. The default checks require standard-library
Python and do not launch the simulators. The optional JavaScript
programs enumerate the structural assays and were tested from local
files under Node.js 24.24.0.

```bash
e=examples/research/duet/experience
python3 -BS "$e/verify_inheritance_studies.py"
python3 -BS "$e/verify_inheritance_studies.py" --history --node
python3 -BS "$e/verify_continuation.py"
python3 -BS "$e/check_publication.py" --history
python3 -BS tools/release/privacy_guard.py --working-tree-only
```

For just one comparison, add `--section` with `conditional`, `matched`,
`growth`, `choices`, `linkage`, `price` or `switch` to the new verifier.
The receipt checks also apply in this mode. For raw reruns use the
[conditional and matched](natural_ties/REPLAY.md), [growth](duplication/REPLAY.md),
[activation](duplication/activation/README.md), [linkage](linkage/REPLAY.md),
[ancestry](linkage/pivot/PROCEDURE.md), [input replay](linkage/pivot/histories/REPLAY.md)
and [price](headroom/from_birth/transfer/REPLAY.md) instructions. For an
interactive view use the [reader generator](memory_view/README.md).
The source tree contains compact observations, checksums and recreation
procedures. Many large intermediate frames are regenerated on demand.

## Identifier checks

The new verifier compares assigned identifiers across all seven schedules,
including reserved fields for early extinctions and unused follow-ups.
These counts are design checks. They say nothing about how many
histories were actually simulated. With `--archive` pointing at the
extracted historical evidence data directory, it also verifies the
earlier panel hashes and checks the combined assignments against 6,109
prior keys. This extends the earlier CSV scan to include schedules
defined by source code. It covers the named suites only.

The check exposed [one reused identifier](headroom/from_birth/transfer/OVERLAP_PLAN.md)
in the price study. The [exclusion plan](https://github.com/jedufa/emergence/commit/69e81313a4d64cec407b053b3908daa3538fe1df)
was added after partial forecasts and before opening the challenge
outcomes. The assigned panel remains primary. The supplementary tables
exclude this one key throughout.

## Failures and controls

* The original assignment collided with an existing key. It stopped
  before the first primary simulation. See the [amendment](duplication/AMENDMENT.md).
* During restart some pre-outage observational summaries were available.
  The original keys, endpoints, predictions and scoring rules remained
  fixed. See the [growth log](duplication/LOG.md) for initial software
  failures, the score replay and the representative CPU gate.
* A [trace assertion](duplication/activation/INTERRUPTION.md) exposed
  the coexistence of a fresh silent unit and two inherited copies.
  Subsequent subset analysis retained the first rejected case. A raw
  comparison initially omitted its two key columns. Fixing the reader
  reproduced all measurements.
* The consolidated verifier rejected an uncommitted ledger update
  against the preceding manifest. After the ledger and manifest were
  staged together the same checks passed. The first ledger draft
  serialized a digest object in place of its hexadecimal value. We
  corrected it and independently recomputed every byte count and hash
  before its first publication.
* Earlier research checks passed again with the original historical
  archive. The CPU software suite's 398 passes, one skip, three
  expected failures and two deselections are a software regression
  check. They do not qualify a GPU route or establish the validity
  of the scientific hypotheses.

## Before the next experiment

Put its proposed keys in an external text file, one unsigned decimal
integer per line. Run the new verifier with `--propose PATH` before
adding any of those assignments to the repository. Add `--archive DIR`
for the historical panels. The command checks current evidence hashes,
the scheduled ranges above and recognized identifier columns in the
current research tables. It rejects internal duplicates, collisions
and out-of-range values. It writes no files and reserves nothing.
The historical archive check is limited to the named panels. Future
experiments still need to record schedules, including unused keys,
and extend the checks to any new sources or naming conventions.

## Closing checks

The [growth study](duplication/README.md) finished at 16:14 UTC.
Both marked-entry exceptions then went through the [new-field replay](duplication/withdrawal/README.md).
The prospective key check rejected the first attempt to validate
these fields while the finished panel was uncommitted. After binding
the panel in the source manifest, the same 32 keys passed against
94,966 known identifiers. A deliberate collision check found both
the reused price key and the last unused follow-up reservation.
The later row diagnostic reused the same 16 copy fields by design.

The original and new verifiers and the privacy check each caught
a pending file when run during publication. These included the
transfer log and receipt ledger before their new manifests. One
staging attempt also encountered a temporary index lock. The
index was clean after the other operation completed. We staged
the same files and repeated the checks after publication. No
exception was added. The historical archive verifier uses the
earlier 34 plans. This continuation has its own 36 receipts.
