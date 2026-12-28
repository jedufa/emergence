# Duet vector4 production promotion

## Decision and evidence

Use the terrain-corrected vector4 implementation for new W32 six-row Duet
campaigns on compute capability 7.5. The replay matched the original
425,984 scientific rows, across 87 original batches and 43 columns, with
a reported active-batch speedup of 26.28×. The review independently
recomputed all 87 batch CSV digests, matched all inputs in order, and
reconstructed both tick totals and condition totals from the complete
returned result. The original complete CSV was retained by the operator;
the returned batch digests and byte-identical result report are the
comparison evidence.

| Measure | Original | vector4 |
| --- | ---: | ---: |
| Active batch time (s) | 28,311.07 | 1,077.42 |
| Executed world ticks | 5,887,247,589 | 1,477,819,047 |
| Logical world ticks | 5,887,247,589 | 5,887,247,589 |
| Worlds alive at fork | 94,323 | 94,323 |
| Worlds alive at end | 4,924 | 4,924 |

The complete benchmark also compared independent held-out assignments
and all 18 archived rows. The kernel source inventory and build flags
on this branch match the successful benchmark report. The integration
changes launch plumbing and work accounting only. No CUDA kernel,
scientific semantics, archived row, seed or result format changes.

This evidence applies to the Duet route and its supported seven-field
plan. Packed fields, occupancy, fixed W32 geometry, memory representation,
controller width and experiment-specific semantics limit generalization.
Other Emergence CUDA providers and their science contracts remain
unchanged. For architectures other than compute capability 7.5, continue
using the established GPU backend until an appropriate hardware
comparison demonstrates compatibility. The original baseline is also
available for exact historical replay and debugging.

## Production procedure

Use a fresh checkout of this promotion branch and a separate run root.
Never change an existing campaign's source or input manifest. Use an
idle GPU, Python 3.10+, compatible C++20 compiler and installed CUDA
toolkit. The successful GTX 1660 Ti runs used GCC 13 and CUDA 12.4.

```bash
d=examples/research/duet/experience/cuda
export CXX=g++-13
python3 -BS "$d/test_production.py"
python3 -BS "$d/production.py" rehearse
```

The first command exercises the launcher using command doubles and
archived rows. The second runs the 512-world hardware rehearsal and
verifies the restart, all 18 historical rows, shared entry fingerprints
and completed-run repeat. It does not start a science campaign. Both
rehearsal and production launch compare the fresh vector4 executable
with baseline GPU controls. They use no CPU simulation. Stop on any
mismatch or missing accounting.

After the rehearsal passes, use the approved science plan and a new root.

```bash
python3 -BS "$d/production.py" --root "$RUN_ROOT" --plan "$APPROVED_PLAN" --detach
python3 -BS "$d/production.py" --root "$RUN_ROOT" --status
python3 -BS "$d/production.py" --root "$RUN_ROOT" --verify
```

The final command audits a stopped or completed run. The same launcher
supports `--stop`, foreground execution and resume with the frozen plan.
Use the same root and checkout on restart. The default root for new
production runs is separate from the original launcher's root. The
original `mission.py plan` remains the plan generator. Existing
`mission.py dry` and `campaign.py` invocations retain their historical
meaning; the current rehearsal and production commands are above.

Each launch binds binaries, source inventory, settings and startup
controls to the existing durable commit protocol. Each child validates
the schema, order, exact work and device allocation accounting. Each
batch receipt binds the child output digests and work counters. The
audit recomputes physical and logical counts per child, including
allocation-driven subdivision. Only a CUDA allocation failure permits
subdivision; no automatic CPU or baseline substitute occurs.

## Limits

The full replay tested the vector4 executable, with original batch
boundaries. It did not exercise this new production-controller adapter.
The adapter has local integration and fault tests; complete the GPU
rehearsal before the first new campaign. Timing includes validation
and readback; logical counts include reused development. No achieved
occupancy counter result was available. This is a production route for
the demonstrated science instrument, not blanket qualification of
other GPU paths or future semantic changes.
