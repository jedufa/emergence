# Can the observer consume six synchronized output streams?

This benchmark replays the **summary workload** of A and B through a real CPU scanner and a bounded queue. No GPU is involved. Rates are simulated arrival targets expressed in the original histories’ actual world-ticks. A fast reader never implies a fast simulator.

## Findings and recommendation

**Queue the complete native summaries and sync them in batches.** For the observed A+B mix, the compact reader with a sync every 24 packets met the 100 ms latency and no-stall criterion in all nine paced trials. Different mixtures can overload the same pipeline. The all-early-extinction stress case at the highest rate saturated the disk path in all three trials, even though its in-memory path stayed within budget.

Each cell shows median p99 latency over three trials, in milliseconds. The three rates refer to aggregate tick-equivalent input. All cases below use bursts of 24 complete origins.

| Workload and reader | 1.5 million/s | 3 million/s | 9 million/s |
|---|---:|---:|---:|
| Observed mix, Python in memory | 110.66 | 200.96 | 1,470.66 |
| Observed mix, native in memory | 21.07 | 5.51 | 13.70 |
| Observed mix, native batch sync | 23.13 | 46.98 | 22.09 |
| Entrants only, native batch sync | 10.46 | 18.88 | 15.94 |
| Early losses only, native in memory | 5.05 | 4.73 | 2.42 |
| Early losses only, native batch sync | 16.54 | 7.11 | 122.45 |

At 9 million/s on the observed mix, changing only the native sink from a sync on every origin to one per 24 reduced median p99 from **172.01 to 22.09 ms**. In the corresponding unpaced tests the median changed from **494 to 6,314 packets/s**. The all-early stress case at 9 million/s would demand about 9,772 packets/s. Its unpaced batch sink handled a median 8,478 packets/s. The paced runs filled the 96-slot buffer and stalled the feeder. All data was eventually checked and all persisted trials passed full readback.

The native RAM case at 9 million/s on the observed mix took a median p99 of 2.29 ms with single arrivals and 13.70 ms with synchronized bursts. Tail delays vary by host scheduling. For instance, the observed mixed batch sink had a larger p99 at 3 million/s than at 9 million/s. Three short measurements cannot establish a capacity guarantee or a general latency curve.

### Deployment proposal

1. Give each producer sequential identifiers and a bounded queue. Retain the native bytes and state references until the storage service acknowledges a complete synced batch. Separate fast detection from durable acceptance. Make duplicate delivery and restart safe before live use.
2. Budget in **packets, rows and bytes per second**. At the 9 million/s stress target, a hypothetical 100 ms stall plus one 24-origin burst would require about 94 mixed slots or 1,002 early-only slots. An initial 1,024-slot buffer at 32 KiB would cost 32 MiB for payload slots alone. This is sizing arithmetic. Only 96 slots were measured.
3. Start with a batch limit of 24 and add a time limit for partial batches. Test a separate writer and offline full verification while the compact reader identifies anomalies. Reduce ingress when backlog grows. A larger ring cannot fix a sustained deficit. Confirm any proposed run-length encoding of zero-tick tails with exact reconstruction of every row.
4. Test these choices on the actual GPU host with its storage and the expected origin mixture. Include sustained runs, transfers and checkpoint generation, backpressure, reader restarts, evidence recovery and instrumentation-on/off timing. With uncompressed persisted packets alone, a continuous 3 million/s at the observed mix projects to about 166 GB/day. The early-only stress mix projects to about 1.91 TB/day. Checkpoints, traces and replication add separate costs.

## Reproduce

From the repository root on Linux with Python 3.10+ and g++ supporting C++17, run the synthetic unit tests and display the stored measurements.

```sh
python3 -BS -m unittest -v stream.test_stream
python3 -BS -m stream.summary
```

With the two original private survey directories available, audit the original inputs, recorded work, summary digests, timing arithmetic and aggregates, or time a new run. Use a fresh path on the filesystem of interest. Temporary evidence is written to its parent directory.

```sh
python3 -BS -m stream.measure samples/A samples/B --audit
python3 -BS -m stream.measure samples/A samples/B --results fresh.json
python3 -BS -m stream.summary fresh.json
```

The audit is read-only. Timings are observations. Replays can independently check their accounting but cannot reconstruct elapsed times. The development survey and timing inputs are separate. Public synthetic tests exercise the reader and queue without substituting fake data into any timed result.

## Input and observation contract

A and B contribute **1,536 starts**, including 1,221 extinctions before the challenge. One packet contains 24 development rows plus a census and a status. Every entrant also supplies four intact and four restricted challenge rows. The packet header contains the original seed and the previously recorded prefix and source digests. The 109 native columns are reconstructed in source order. The development observer prefix, which the original Python adapter discards, is reconstructed from the native constants. These are reconstructed summaries, not a capture of original pipe timings or GPU output.

Before timing, the original survey verifier checks each compressed record, both source tables and aggregate counts. Reconstructing the wire values and running the Python parser again must reproduce the entire original summary, including its canonical record digest. The C++ scanner must match all 27 projected values for every start. Every timed pass checks an ordered digest over packet contents, ordinal, alert mask, projections and row counts. Reordering, corruption, an omitted extinction, or a skipped zero-tick row fails the run. There is no output filtering.

| Cohort | Starts | Actual world-ticks | Window rows | Zero-tick rows | Input MB |
|---|---:|---:|---:|---:|---:|
| A+B in survey order | 1,536 | 20,032,571 | 39,384 | 29,835 | 12.46 |
| Reached challenge | 315 | 18,908,028 | 10,080 | 1,845 | 4.50 |
| Early extinction | 1,221 | 1,124,543 | 29,304 | 27,990 | 7.96 |

The two subsets partition the same histories. They do not add independent samples. At **3 million ticks/s** the observed mix would produce about **230 packets/s and 5,898 windows/s**. Entrants alone would need 50 packets/s. Early losses alone would need 3,257 packets/s and 78,176 windows/s because even histories that end early emit their complete fixed schedule. The last mix is a deliberate stress case.

## Two scanner designs

* **Python** rebuilds the full survey object via the original adapter, verifies its development and challenge rows and computes canonical JSON evidence hashes.
* **Native** reads the numeric CSV fields directly, validates the phase, times, identities, accounting and census, reduces to the same decision inputs and avoids constructing and sorting nested JSON. Its output is a compact projection. It does not publish or hash the canonical Python JSON representation. The difference measures a change in workflow as well as language.

Both compute a SHA-256 digest over each raw packet and derive the same flags for extinction, structural and behavioral prediction errors, lost survival and reversal. Raw bytes stay available for full offline reconstruction in the persisted version. The native reader is specific to the current W32 survey schema, the original food field, and modes 0 and 8.

## What was timed

* All 39 conditions run three times, rotating profile and scanner order. Unpaced trials time just the consumer from memory through the selected sink. For those trials Python reads each set once, native RAM eight times, batch sync twice, individual sync once. Repeating archived records increases the timed work only.
* A feeder process models six logical producers with synchronized completions. A burst releases 24 complete origins together, four per logical lane. The last incomplete burst is preserved. Its release time is the cumulative number of actual world-ticks divided by the aggregate target. A comparison uses single releases for the mixed native RAM case at 9 million ticks/s. No independence or synchronization speedup is assumed.
* The feeder copies complete packets to a 96-slot shared-memory ring, each slot 32 KiB. One consumer processes them in order. When full, the feeder blocks and counts stalls. It never advances the original deadlines to hide backlog. The timed early-loss series concatenates four passes over exactly the same data. The other paced profiles use a single pass in each trial.
* The disk sink appends the original packet with a 257-byte sequence, length, decision mask, digest and observation vector. It flushes and calls `fsync` before acknowledging the record or batch. The last partial batch is always synced. Initial file creation and directory sync are outside timing. A complete byte-for-byte readback occurs after timing, then temporary evidence is removed. Sync success measures the host filesystem's behavior and provides no physical power-loss guarantee.
* Latency includes feeder delay, queueing, scanning, evidence hashing and applicable synchronization. Each frame in a batch receives its batch's completion time. `ring_peak` measures submitted packets awaiting removal. `scheduled_peak` counts all packets due but not yet acknowledged, including feeder backlog and batches awaiting sync. `drain_ms` is the interval from the final scheduled release to the last completed acknowledgement.
* An engineering check chosen before measurement requires zero ring stalls, p99 due-to-ack latency at most 100 ms and final drain at most 100 ms. Report the number of trials meeting all three. This is a local benchmark criterion. A failed trial with no data loss can still mean burst latency was excessive. Nominal rates incorporate the full interval before the first burst. Unpaced tests are better indicators of scanner headroom.

Not measured here are simulation instrumentation, PCIe transfer, checkpoint-state generation, rendering, network I/O, full trace extraction, GPU-side reduction, AI analysis, ledger publication or restart recovery. Machine contention, storage topology and workload composition affect the results. The stored JSON records all source and data fingerprints, schedules, per-trial latencies, wall time, process CPU time and verification digests.
