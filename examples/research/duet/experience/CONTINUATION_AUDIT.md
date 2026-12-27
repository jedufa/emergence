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
