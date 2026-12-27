# Evidence and publication checks

The [results](INHERITANCE.md) continue the earlier handoff on the
research branch. We kept CPU research tools separate from the
production simulator. The earlier evidence archive was checked
against the digest in [its release record](OPPORTUNITY_RELEASE.md).
All 2,095 checksums and the complete historical analysis passed.
That archive describes the earlier experiment.

## Reconstruct the chronology

The [protocol ledger](CONTINUATION_PROTOCOLS.csv) identifies 34
protocols. Read each plan in its own context. Some are responses
to a result already seen. The snapshot time records an original
working commit containing the plan. The public time records the
first matching commit on this branch. Publishing source, large
observations and manifests took multiple passes. Some snapshots
were local Git objects and may be absent from a fresh clone.
The public commit column offers a resolvable copy of every plan.
Compare bytes rather than assuming that a date on GitHub proves
the plan was made before a run. In particular, the paid forecast
threshold was selected on the earlier sample. Its rule and launcher
were committed locally before starting the new sample.

The [inheritance log](filters/inheritance/LOG.md) covers pilot errors,
recoveries, amended checks and intentional negative results. Each
follow-up report describes the scope of its technical controls.
Repeated builds are technical checks of specific histories. Additional
fields reuse the entry population. Only independently assigned starts
count as new origins.

## Intermediate manifest discrepancies

The release script reads the working bytes of paths known to Git.
When another file changed before staging, its digest sometimes went
into an earlier manifest. We compared the entire Git tree against
each source manifest for the first 46 public commits after 760923b.
The file lists matched. Seven intermediate manifests had one
premature digest each.

| Earlier branch commits | File with a premature digest |
| --- | --- |
| aedd97807, e3a9d59e3 | opening/gradual/README.md |
| eee82c1f3 | filters/inheritance/outputs/run.py |
| 9f824ff30, bed3e7873, c4cccd1b2, e5425852c | CONTINUATION_PROTOCOLS.csv |

The driver discrepancy involved disambiguating two analysis labels
in the header. The C++ trajectories and observations are unchanged.
No measured table had a mismatched digest. Those commits remain
available as written. Use the complete branch snapshot to verify
the study. During final assembly we stage all changed tracked files
before regenerating the manifest and verify the resulting Git tree.

For a fresh clone containing the public history run the following
from the repository root. The script checks the exact plan objects,
the current manifest and its membership. The optional history check
reports all earlier discrepancies and fails on an unlisted difference.

```bash
python3 -BS examples/research/duet/experience/check_publication.py --history
```

## Verification on 27 December 2026

The [science snapshot](https://github.com/jedufa/emergence/commit/6c0d72491c2a3680eec9f645960ef926640cdb0a)
contains the continuation through the last true-history census.
The simulation and table work used little-endian x86-64 Linux, Python
3.12.16 and GCC 14.2.0. The Python research suite used Python 3.14.11
and pytest 9.1.1. No GPU job was launched. No production source
changed. The checks apply to these research experiments.

### Inventory and recovery

All 904 entries of the [earlier source inventory](HANDOFF_INVENTORY.json)
matched the original Git blobs at 4f5d713. All 21 available artifacts
matched the recorded byte counts and SHA-256 values. The public
handoff and indexes omit the account-specific links and temporary
locations in the original records. No earlier commits were rewritten.
Recovery can use the exact names in [the file list](HANDOFF_FILES.md).
The current study is in Git. Its measurements are separate from
the earlier evidence archive.

The first privacy check on the local research working copy reported
an unexpected reference namespace for local research snapshots.
The unmodified working-tree guard passed on a clean single-branch
checkout of the published files. The check covers current source
files. It does not certify every historical commit or remove older
metadata from prior versions.

### What the checks exercise

* [The continuation verifier](verify_continuation.py) reconstructs
  the retained panels and tests, checks file and protocol digests
  and builds the offline timeline twice. The archive option also
  compares earlier measurements and key assignments. The replay
  option compiles and runs selected histories from zero. It does
  not repeat every world in the full investigation.
* Stage-specific checks also used raw states for entry, inheritance,
  counterfactual scoring and terminal frame comparisons. See the
  [no-new-mutation guide](origin_link/no_new/REPLAY.md), [output
  partitions](filters/inheritance/outputs/README.md), [return of
  real inputs](filters/inheritance/outputs/restore/README.md),
  [older-reading tests](filters/inheritance/outputs/older/README.md),
  [conditional test](filters/inheritance/outputs/older/ties/README.md)
  and [forecast guide](headroom/from_birth/forecast/REPLAY.md).
* The offline timeline uses 107 recorded observations and 720 continuation
  outcomes from switching fields. Data, controls, SVG bounds and deterministic generation
  were checked. Browser rendering could not be visually inspected
  because the installed launcher lacked its executable.

### Retained technical failures

Pytest initially imported two independent studies under the same test
module name. Packaging the new independent study resolved collection.
The first combined test run while other work was active had 352 passes,
11 failures and 19 setup errors. All 30 incomplete cases had compiler
subprocess failures. The logs showed 15 terminated compiler invocations.
The subsequent serial run passed all 382 collected tests and 225
subtests, and the four conditional tests added separately also passed.

The first combined live verification repeated the original-field
control and then lost the ancestry compiler before the ancestry run.
For the second attempt, GCC used more frequent collection of its own temporary
objects with `--param=ggc-min-heapsize=32768` and
`--param=ggc-min-expand=12`. The simulation source, optimization
levels, interventions, inputs and comparisons were unchanged.

That attempt matched both ancestry records. The operating system
then terminated the first unedited history replay. We changed how
the verifier manages temporary directories. The first two checks now
release their privately generated recordings as soon as the receipt
matches. The history remains available for the allele screens.
Verification of user-supplied recordings still reads the original
directory in place. The scripts continue to check exactly the same
data. The earlier runs and the two interrupted combined attempts
are technical repeats. They introduce no new scientific observations.

To verify the earlier Git inventory, run the publication check
above in a full clone. To also compare the 21 earlier artifacts,
supply `--artifacts` with a directory containing those files at
their recorded names. The artifact directory is optional and is
separate from the extracted historical data folder.

```bash
d=examples/research/duet/experience
python3 -BS "$d/verify_continuation.py" --archive /path/to/extracted/data
python3 -BS "$d/verify_continuation.py" --replay --verbose
python3 -BS "$d/check_publication.py" --history --artifacts /path/to/earlier/files
python3 -BS tools/release/privacy_guard.py --working-tree-only
python3 -B -m pytest -q -p no:cacheprovider "$d"
```

In a separate check from step zero, the later-birth replay verified
22,177 births, selected child 171944 at step 58,289 and reproduced
extinction at 59,003 after undoing the change. Two independent
histories also matched every reported window and available native
frame digest. Index 0 died at step 1,066. Index 9 reached 72,000
with 450 agents and 213,695 cumulative births. The first is a
deliberate check of the short failed paths in the panel.

## Final check of the integrated investigation

On the [integrated snapshot](https://github.com/jedufa/emergence/commit/a1c3f1931f01e91d148b11938e9383c55789a71d),
a clean checkout matched all 1,118 manifest entries in the experience
studies. The published history check read 58 commits after 760923b,
verified the 34 plan copies and found only the seven intermediate
discrepancies listed above. The working-tree guard covered 5,091
files and returned no findings. The complete offline command with
the earlier archive passed. The 42 embedded regression tests are
a subset of the focused research suite. They add no new test cases
to its total.

The final replay used the shorter-lived temporary recordings and
the GCC memory settings above. The combined command passed the
original field, both pedigrees, the new birth histories and both
independent replays. The first unedited recovery verified 27,430
challenge births and ended with 396 agents. Of 792 memory strands,
728 retained the changed sign at the marked site. Descent through
the child's strand and preservation of that sign are different
measurements.

Only documentation and its manifest were updated after this
verification snapshot.
