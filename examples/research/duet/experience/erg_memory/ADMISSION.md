# ERG observation and admission record

On 28 December 2026 three distinct jobs reached a telemetry hold.
The 114-row and 380-row attempts committed zero rows. The larger copy
panel last reported **39,936 of 40,960** rows in 312 batches, with 128
more marked in flight. Its progress time preceded the hold. A later
live check found a free device with zero active or queued jobs. The
reported in-flight rows are unconfirmed. Keep the original held snapshot
even if a separate verified observation becomes available. Do not count
any held row as science or infer execution cost from zero charged seconds
on a nonterminal progress record.

The client could not resume a held native job. No controls or local
reservations were modified. With the larger attempt held, prioritize
the already registered 792-founder key-disjoint sensitivity panels
while the host is checked. These are independently admitted jobs on
the fixed subset. All scientific comparisons still require complete
native audits. Neither a smaller cohort nor additional retries can
increase the total number of distinct origins.

The five-arm 792 copy panel passed ERG's native audit. The seven-arm
fresh panel subsequently entered the same hold at 5,504 of 5,544 rows,
with 40 unconfirmed in flight. Its native audit had not started. The
next status check again returned a free GPU. The research interface
permits pause and cancellation for native panels. Only the fixture
template advertises resume. A successful client exit can report a hold.
Read both state and audit status and require the complete approved export.

The expansion changed the analysis digest with the gateway revision.
The copy and fresh frozen plans agree on the new digest. The copy
export matches its frozen plan. The native engine digest is unchanged.
[Verification](verify.py) now checks the exact source and analysis pair
on every completed export. Unknown pairs fail verification.

A fifth telemetry hold at 17:07:11 UTC affected the two-arm 8,192
intact versus substitution plan before its first confirmed batch.
At 17:07:40 UTC ERG returned a free GPU, zero active and queued jobs
and a complete process query. The original job remains a separate
unverified attempt. The two withdrawal contrasts can still identify
the intact duration difference using their common term. Do not infer
paired intact versus substitution flips from their margin difference.

At 17:12:53 UTC the 8,192 withdrawal versus intact pair also reported
a telemetry hold. The last confirmed progress was 11,136 of 16,384
rows in 87 batches. The 128 in-flight rows remain unconfirmed. The
read-only monitoring sample at 17:12:31 showed one compute process and
87% utilization. The sample at 17:12:41 showed zero processes and 99%
utilization. Both reported complete, untruncated process queries and
the observed lease was owned. At 17:13:11 the host reported a free
lease and zero active or queued jobs. The monitoring stream cannot establish
the reason for the native admission decision. GPU load and process counts
can be sampled on opposite sides of a process exit.

Stop the remaining 8,192 submissions pending reconciliation. The original
three large attempts are preserved. The new primary check uses a smaller
cohort and separate assignments. No held prefix supplies any outcome.

## Recovery on 28 December 2026

Authenticated status at 17:38:23 UTC showed a free GPU, zero active and
queued jobs, no holds and enabled native admission. Capability metadata
identified revision 45a77d68c. The new frozen plan retains the previous
engine and analysis hashes. The six held originals were retrieved by
their existing identities. All six now have complete native audits and
verified summary bytes. They retain their original source revisions.
Each final record contains its previous observation in prior_hold.
Counting only the final state adds 79,766 rows, with no second vote for
the observed partial work. Recovered overlaps agree with completed
comparisons at the same sample size. No held request was resubmitted.

The host kept the original hold's active batch seconds and ETA in all six
recovered results. Three still show zero active seconds. The verifier
checks those values against the earlier observation and keeps ordinary
completion checks strict. Exclude the inherited rates from speed analysis.
Duration contrasts use cumulative logical world ticks only. A complete
recovery permits the remaining registered withdrawal versus substitution
pair. The intact versus substitution and withdrawal versus intact pairs
are already available. No further structural rerun is necessary.

## Separate terminal incident

At 17:59:09 UTC the fresh-sign withdrawal job on 2,048 founders
[failed](attempts/wiring2048.json) with native_execution_failed.
The last update showed 3,968 committed of 6,144 assigned, 128 in flight,
no summary, no native audit and no retry permission. These rows are excluded.
The public adapter maps several worker errors to the same reason. A host-local
worker diagnostic is required to identify the cause. The next live check
at 17:59:51 showed no active or queued work, zero holds, a free lease
and enabled admission. The independent copy duration comparisons have
different plans and do not use any part of the failed observation.

At 18:06:09 UTC the [8,192 row-three pair](attempts/row_lag.json)
also returned native_execution_failed. Its last progress showed 15,104
of 16,384 rows committed and 128 in flight. No audit or retry was
available. Further launches stopped, including the planned exchange
pair. At 18:07:14 the gateway reported zero active or queued jobs,
a free GPU and no holds. That status alone cannot resolve either
failure. Neither job was resubmitted. All six earlier telemetry holds
remain fully recovered. The public adapter maps several failures to a
common code, so these incidents cannot be attributed to the old race.

## Later observation of the two failed jobs

A new authenticated resume returned both originals as completed.
The fresh-sign withdrawal job was updated at 18:18:36 UTC and the
row-three comparison at 18:19:18 UTC. The client retrieved each by its
previous job identifier, matched the frozen plan, revision and engine,
and verified the native audit status, approved bytes and summary digest.
Both reported zero missing rows and no contradictions. The cause of
the earlier process failures remains unknown here.

The incident snapshots stay in [attempts](attempts). The complete
[wiring](data/wiring2048.json) and [row-three](data/row_lag.json)
observations supersede them for scientific analysis. The 6,144 and
16,384 assigned rows contribute once. Both active batch times equal
those on the earlier incomplete snapshots, so exclude them from
throughput comparisons. Neither job was resubmitted by this client.

## Later exception comparison

Five new 8,192-origin jobs finished and passed native and export
checks. The [exception comparison](exchange/EXCEPTION.md) then reported
a telemetry hold at 20:09:17 UTC. The [snapshot](data/exception.json)
records 175 committed batches, 22,400 of 49,152 rows and 128 marked
in flight. The audit had not started. The job gave no approved
summary. None of its counters contributed to the results.

At 20:10:23 UTC the status service reported online, a free lease,
no active or queued jobs and no resource holds. The job itself still
reported a nonretryable reconciliation hold. Native controls advertised
pause and cancel. Resume belonged to the synthetic fixture. We stopped
dispatch, kept the original job identity private and left the planned
fresh withdrawal comparison unsubmitted. Host-side diagnostics are
needed to determine the cause. The public telemetry repair for a
specific process-exit race does not establish that race occurred here.
