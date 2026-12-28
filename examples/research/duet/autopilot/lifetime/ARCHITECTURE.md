# D1/D2/D3/D5 controller boundary inventory (current Duet routes)

## What is actually evolvable

- [Fixed native controller](../../../../../engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu)
  votes over seven actions from 16 current features. These include
  physiology and local environment, age, occupancy and UID/clock
  parity (route-specific masking). This is an inherited decision
  policy, not autonomous online learning; holding the extra circuit
  constant does not hold those other features constant.
- [Ordered growth](../../experience/growth/genome.hpp) expresses
  diploid strand signs and motor magnitudes, point edits, growth,
  shrink and optional copying on birth. `Pair::edge` requires
  increasing index or strictly ordered rank. Each row synchronously
  reads earlier rows' preceding states. With six rows, no input
  older than six readings can affect a private circuit state.
  Newborn states are zero. Physiological and ecological state can
  nevertheless encode earlier events.
- [Delayed-link build](../../experience/duplication/delay/queues.hpp)
  adds up to two extra scalar slots on a physical link or sensory
  input; six ordered rows can carry at most 18 readings of private
  history through a chain. Paid sham maintains and pays for queues
  but does not read the extra delay. Delay changes are inherited at
  birth; they are not updated by individual success. Signed-harvest
  input introduces both information and an extra mutable channel.
  The matched silent-input experiment separates signal availability
  from that extra mutation opportunity, at the whole-history level.
- [Self-diagonal build](../../experience/duplication/recurrence/PROTOCOL.md)
  enables inherited self-links −1/0/+1, fixed for the individual's
  lifetime. The clipping bound is ±1023. A recurrent state has no
  finite structural look-back limit, but saturation, oscillation and
  destructive interference can erase its information or make it
  useless. The 64-update [replay](RESULTS.md) proves some persistent
  differences, not storage of arbitrary learned cue associations.
- [GPU vector4 policy](../../experience/cuda/final/policy.cuh)
  combines memory motor votes with inherited native features.
  Feature 14 (clock) is zero in this route; identity parity,
  age, physiology and environmental features remain. Its presently
  admitted experimental interventions differ from CPU delay/loop;
  do not infer CPU results apply to the GPU model. Review the
  [peer track rules](../../../../../docs/release/CPU_GPU_RESEARCH_TRACKS.md).
- None of the three named CPU experimental controllers has an
  expressed lifetime synaptic weight update rule. This is a scoped
  source inspection, not a claim about every package or route.
  The wider engine may have other memory systems.

## Next engineering choice

Measure existing recurrence before adding a mechanism. A gated
persistent state or evolvable feedback-dependent update is an
option, not an instruction to install it as a shortcut. Keep
computation costs, state reset at birth, mutation accessibility,
cue opportunity and sham costs matched. Do not prescribe which
cue should map to which action. Separate new mutation operators
from changes in lifetime state dynamics. If a synthetic-only
controller is introduced for a positive control, it must never
seed the evolutionary reference population.

D2 needs an isolated evaluator whose cue is visible without also
signalling correct response, consequence feedback reaches the
chosen sensor route on the intended tick, and the same individual
delivers choices across both reversals. Hold native features
constant in a private scoring replay to distinguish state
mechanism; do not call that artificial replay an ecological result.
An ecological test must preserve physical costs, account for deaths,
and demonstrate matched reset/sham and an independent rule family.
No deterministic short DAG can solve a held-out persistent
association after identical >18-reading histories solely through
that DAG; behavior could still use external/physiological memory.

D5: the delay study records end-state and private memory hashes and
does fresh-copy continuations at its entry. This is not yet a
publicly demonstrated on-disk, interrupted-resume round trip of
the precise delay/recurrence research model. A native continuation
serialization must preserve two physical strands, RNG/header,
age/identity, dynamic rows, pending delay queues, traces,
local ecology and observer state. Test checkpoint before/after
birth plus queue update against an uninterrupted execution and
prove the observer never changes reference-world behavior.
