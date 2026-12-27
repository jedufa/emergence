# CUDA preparation evidence, 27 December 2026

**Historical record.** The measurements below describe the initial build.
[The GPU-only update](../../../../../GPU_AGENT.md) supersedes its launcher and
integration test. The update compiled again for all four targets, passed 11
backend and six controller tests, and completed a simulated 512-row dry
workflow with two launches using fixture outputs. No physical GPU was used.
The updated launch source ID is
`cbb9169a610988e2e3ff441fc9e91b7e8f8e092ec0eeb1cf0a655ed762860ad0`.

**Decision.** Ready for an attended device comparison. A long unattended GPU
campaign has not been validated. No production assignment, hardware timing,
new evolutionary result or change of the scientific conclusions is recorded
here. Leave the old campaign stopped.

The public starting point was [24cc44a](https://github.com/jedufa/emergence/commit/24cc44aa99eacf332a9b81fca1aee34ff93b389f).
The tested deployment sources and frozen controls are at
[7fc81cc](https://github.com/jedufa/emergence/commit/7fc81cc128b90c3790e1fc22a4c82fece64c6457).
The source ID computed by [build.py](build.py) for all launch inputs is
`a03f8f781ff019bcf8f69bd37f41bb43a7f6b605025c3f2fca540dbcd8709029`.
The [machine-readable record](checks.json) includes binary identities and
the simulated restart receipt. Compiled file hashes are for provenance and
may depend on toolchain and build location.

## Independent comparisons

The [reproduction command](README.md#reproducing-the-checks-without-a-gpu)
runs the checks below. It does not need a driver. The integration step needs
a directory outside the source checkout.

| Check | Observation | Boundary |
| --- | --- | --- |
| Newborn genetics | 69,629 comparisons to existing CPU code, including 388 twins, 1,535 placements, 27,591 losses | Synthetic parents include dense marker assignments. These frequencies have no ecological interpretation. |
| [Archive](archive.json) | 18 of 18 matched. 618 checks, including 36 SHA-256 boundary frames and five extra native row hashes. Seven survived and eleven ended extinct. | Cases selected after outcomes. The historical frame contains the native world, living strands, hidden state and short reading history. It omits the marker bitsets. Marker counters and the separate newborn checks cover those. |
| Second CPU build | Identical result records on all 18 cases with `-O2 -ftrivial-auto-var-init=pattern` in place of `-O3` | Both used GCC 14.2.0 on little-endian Linux. |
| [Optimized kernel on host](host_lanes.cpp) | Nine comparisons with K from 1 to 64. Includes shuffled scheduling, early extinction, the 2,400 transition, all five interventions and all five transmission laws. | Executes 256 cooperative contexts, checks every native and persistent study byte at dispatch ends, excludes spoilage scratch. Long prefixes fast-forward on CPU. Only windows around the switch use cooperative execution in those cases. |
| Older W32 build | All 50 cooperative comparisons passed. Its CUDA executable also compiled for sm_89. | Regression test of shared code. No former campaign was resumed. |
| Launcher and controller | 11 backend tests and six process tests passed, including damaged results, interruption, a stale cursor, exclusion of a second worker, incorrect device output, timeout and OOM behavior | Test doubles for device calls. |
| [Original restart rehearsal](https://github.com/jedufa/emergence/blob/7fc81cc128b90c3790e1fc22a4c82fece64c6457/examples/research/duet/experience/cuda/integration_test.py) | A detached run paused at 3 of 7 historical controls. Resume at width two finished in three batches overall, across two launches. 16,874 executed world ticks. Repeated start left completed data intact. | Temporary GPU command forwarded to real CPU code. Both launches included the four long controls. Published rows matched direct CPU output byte for byte after delimiter conversion. No physical outage. |

The serial reference and optimized code share genetics and other helpers.
Agreement between them alone would miss a common mistake. [archive_test.py](archive_test.py)
pins the SHA-256 of seven pre-existing data files, regenerates each case from
founding and compares the independent historical frames and counters. The
[genetics test](genes_test.cpp) uses the original variable-length code and an
alternative traversal of transmitted row addresses.

The archived cases include a surviving and a failing intervention in the same
population. The two shorter tuning panels alone failed to exercise depth
three at the fork. For that reason the launcher now additionally checks
all 43 columns on four fixed historical cases at the selected K. They include
withdrawals of 365 and 1,308 entries, a reading substitution changing 9,741
score vectors, and a block transmission test changing 29,911 rows. The
selected conditions never enter the assigned results as extra observations.

## Compiler evidence

Built and linked CUDA executables with nvcc 13.0.88, g++ 14.2.0 and
`python3 -BS build.py --build-only sm_89`, substituting each target below.
All used 80 registers per thread and 18,256 bytes of shared memory per block
in the optimized transition. The following are static ptxas reports in bytes,
not runtime memory traffic.

| Target | Stack | Spill stores | Spill loads |
| --- | ---: | ---: | ---: |
| sm_75 | 56 | 44 | 264 |
| sm_86 | 40 | 28 | 56 |
| sm_89 | 40 | 28 | 56 |
| sm_120 | 24 | 0 | 0 |

Device memory ordering, kernel launch limits on the installed driver,
thermal behavior, storage durability and occupancy have no hardware evidence
yet. The static spills, per-birth work and skew between early extinctions and
full populations are possible bottlenecks. The width and K search measures
end-to-end invocations on controls. It cannot certify maximum utilization or
predict five-day throughput.

## Failures and changes retained

- The first CUDA build failed on a warp mask outside its scope. The next
  build exposed 17 device compilation errors involving standard-library
  constexpr calls. The mask is now explicit, and the builder passes
  `--expt-relaxed-constexpr` with `--extended-lambda`.
- Static review found that an ordinary read of a packed live word could
  coincide with a neighboring death's atomic clear. The optimized transition
  now [captures all live bits before the barrier](https://github.com/jedufa/emergence/commit/068c796f07839bcbcbc2b010355d3bc6725e9b62).
  No incorrect trajectory from that hazard was demonstrated. A single warp
  now compacts the pooled-payer list in deterministic order. The nine
  cooperative outputs matched those before the change.
- A rehearsal during simultaneous source edits stopped at the source guard.
  Repetitions on fixed inputs succeeded. Frozen plans and source identities
  are intentional. The supervisor never overwrites a failed result directory.
- An initial leak check failed under process tracing. With leak detection
  disabled, address and undefined-behavior sanitizers passed the newborn test
  and three CPU worlds at 4,807 plus 257 ticks, including a failure. No leak
  result is claimed. The warning build also reported an ignored CUDA unroll
  directive and two unused native locals.
- Both earlier continuation and inheritance study verifiers passed with
  their existing archive. The representative release CPU gate on Python
  3.14.11 passed 398 tests. One raw evidence test skipped. Two documented
  historical sentinels remained deselected. Three expected failures lacked
  the native ACS artifact and never reached their semantic assertions.
  The standalone tests used Python 3.12.16.
