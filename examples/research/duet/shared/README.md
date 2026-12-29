# A shared W32 experiment on CPU and CUDA

[Roadmap](../../../../ROADMAP.md#start-here) · [Request](request.json) ·
[Capability matrix](capabilities.json) · [EIMF and Investigator](../eimf/D2.md)

Use this experimental panel to ask whether a signed food cue and private
state can change a winning action. The science request fixes the policy,
founders, world, field, costs, controls and schedule. A route change gives
a new execution identity while preserving the semantic digest. There is
no automatic backend switch and no formal Qualification.

## Run and inspect

Use the repository Python environment and GCC 13 on little-endian Linux.
The CUDA route additionally needs nvcc, a compute capability 7.5 GPU and
the commissioned workstation's ERG device adapter. Set
`EIEL_DUET_GATEWAY_STATE` to its existing private state directory for
local CUDA admission. Public source alone lacks that adapter. The local
worker takes the same exclusive device lock as the gateway and checks
reservations, telemetry, temperature and memory. Each new run owns a fresh
root. Run validation or planning alone to inspect a request without dispatch.

```bash
request=examples/research/duet/shared/request.json
./tools/bin/eiel science validate "$request" --backend cpu --human
./tools/bin/eiel science plan "$request" --backend cuda --human
./tools/bin/eiel science run "$request" --backend cpu --human
./tools/bin/eiel science run "$request" --backend cuda --human
```

The sample assigns two origins × six arms × 96 absolute ticks. For a held
attempt reuse its exact request, backend and reported campaign ID with
`--resume ID`. A changed request, source or binding fails. Inspect the
Markdown report printed by the CLI. The report holds all assignments,
including deaths, lost origins and inactive controls, exact verification
digests, EIMF evidence, timings and cleanup. The report is the only retained
run output. Transient snapshots are in memory. An unfinished active native
kernel cannot resume from a prior process through this format. A finalized
report can replay an acknowledgement without spending the budget again.
No compatible Canopy projection exists.

`trace=true` permits at most 2,048 assigned world-ticks. It requests exact
per-tick diagnostics including the first founder's history. On CUDA it
explicitly uses the serial oracle as an additional comparator. Compact mode
compares at requested checkpoints and termination and omits the trajectory
and per-agent instrument. A request permits 1–64 unique origins, 1–6 arms,
1–2,048 ticks, up to 32 ordered internal checkpoint ticks, and at most
8,192 compact world/checkpoint pairs. Choose batch widths 1–32, dispatch
windows 1–64 ticks, one CUDA worker or 1–4 CPU workers, and a 1–600 second
worker limit. For diagnostics the effective dispatch window is one tick.
The planner reserves a 1 GiB disk envelope and up to 1 GiB of device memory
on CUDA. The shared admission policy can require more free space.

## Physical rules and controls

[Host](host.cpp) and [device](device.cu) use the serial and cooperative
kernels of the same pinned [W32 source](../../../../engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu).
[Specialization](specialize.py) applies fixed, source-checked replacements
in private build scratch. The historical six-row path and its source hashes
stay unchanged. Only W32 is supported. Founders use the ordinary Duet
initializer with independent, counter-addressed random table entries.
Each world has 256 founders and 512 slots. A CUDA block owns one world.

1. Diffuse waste, update sites, then observe the current site. A sign marks
   the lower or upper half of the frozen D4 2×2 patch ranks. Each visible
   span in `gap_ticks` is followed by one blank (cue zero). Repeat the list.
   Reverse the hidden rule once after each blank using absolute tick arithmetic.
   With D4 enabled, ranks below 144 of 1,024 spoil a gather in one polarity
   and ranks at least 880 spoil it in the other. The sign gives incomplete
   information. With D4 disabled, use the standard two interleaved food
   streams with risk 144 and the independent field key. Reversal then has
   no physical effect. Other D4 seasons, renewal and layout variants remain
   outside this model.
2. [Controller](controller.hpp) V1 has a 96-byte genome, with 72 next-state
   and 24 readout alleles. Two states allow one bit of retention, four
   allow two, and eight can distinguish a sign, context and last outcome
   jointly. All use identical storage and cost opportunities. No performance
   claim motivates the larger table. At state s and cue c the readout
   at `72 + 3*s + c + 1` adds 384 to one of seven native signed integer
   policy scores. Native features saturate at ±127 and the first maximum
   wins. The dot product plus bonus fits int32. Balances clamp at ±32767.
   Division of signed integers truncates toward zero.
3. After choosing, pay one energy unit with probability `cost/128`, using
   the native tick key and UID. Only gathering from positive stock yields
   a signed consequence f. Sole occupancy makes its sign known exactly
   once the action is fixed. The same spoilage bit sets the actual debit
   or credit. Index `9*s + 3*(c+1) + f+1` sets the state for the next tick.
   No target, future observation, polarity bit or test score enters the table.
4. W32 resolves contested movement by lowest UID, attacks, resource
   withdrawal, waste, delayed effects, mortality and mating in its usual order.
   Each accepted child inherits one randomly chosen parental table. One
   in eight births offers one replacement among the 12 expressed loci
   per state. Multiply-high maps unsigned draws to bounded choices.
   Replacement skips the current allele. Unexpressed rows remain inert.
   Newborns start in state zero even on same-tick slot reuse. The native
   genome recombination and mutation controls remain enabled.
5. The counter RNG has no mutable draw cursor. Founder entries use domain
   0xd2000001 and (origin, UID, locus). Inheritance and mutation use
   0xd2000002 and (tick key, child UID). Charging uses 0x71d2c0.
   The field key alone drives patch ranks and standard food timing.
   Neither batch address nor worker identity enters these coordinates.

| Arm | Readout | Update and cost |
|---|---|---|
| active | Current state | Signed consequence, paid |
| masked | State zero | Same transition and cost opportunity |
| inactive | No bonus | Same transition and cost opportunity |
| uninformative | Current state | Replace the feedback input with zero, paid |
| adaptive | Gather on predicted good sign, move north otherwise, no blank bonus | Remember the relation of cue and last informative harvest, paid |
| baseline | No bonus | No acquired state or charge |

The uninformative intervention affects the new feedback channel only.
Physical energy remains visible to the native policy. Evolutionary controls
still inherit tables and have matched edit opportunities per birth. The
diagnostic reference in [test_controller.cpp](test_controller.cpp) cannot
enter a campaign.

## Exchange and extension gate

[The wire format](checkpoint.py) enumerates fixed-width little-endian
columns for the native header, RNG and clock, fields including pending
events, individual identities and ancestry, genomes, expressed policy,
private state, costs, mutation totals and last decisions. W32 already
stores these columns contiguously. Padding, unobserved spoilage scratch,
pointers and timing are excluded. The format binds source, science,
assignment, logical cursor, physical cursor and payload digest. Extinction
stops the physical clock. The logical horizon still counts the assignment.
Version or dimension changes require explicit conversion or rejection.

```bash
./tools/bin/emergence-python -m pytest -q -o addopts='' --import-mode=importlib examples/research/duet/shared
./tools/bin/emergence-python -m examples.research.duet.shared.verify examples/research/duet/shared/request.json
```

The second command runs four admitted panels. It compares all canonical
fields after each tick, exchanges actual serialized states in both directions
at every declared boundary, and checks separate uninterrupted endpoints with
a different dispatch window, batch width and CPU worker count. It rejects
route duplication, checks all assigned outcomes and compares EIMF results
while preserving route-specific attestations. For timings use a compact
request with `--benchmark 3`. Each repetition builds in fresh scratch.

For another mechanism version the request and exchange format if semantics
change, add bounds and controls in [science.py](science.py), extend the
shared host/device functions, specify newborn behavior and charge, and
add exact unit and adversarial restart fixtures. Check the original
source verifier and both ordinary routes before publishing any change to
the matrix. Extend EIMF offline, then test Investigator admission, replay,
the gateway allowlist and negative cases. A new remote template needs its
own commissioning, allocation and grant. The [ERG preflight](../autopilot/gateway/README.md)
rejects both D2 templates before scheduling in this revision.
