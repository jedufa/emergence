# Simulation repairs and evidence, 30 December 2026

[Roadmap starting point](../../ROADMAP.md#start-here) · [Historical engine audit](ENGINE_DEFECT_DISCOVERY_AUDIT_20261230.md)

The audit describes several historical revisions. I reviewed the public engine at
[main c7528808e907f85f4ba63c9e5ef6121244fda98a](https://github.com/jedufa/emergence/commit/c7528808e907f85f4ba63c9e5ef6121244fda98a),
including fixes that were already present. I also used the public reproductions at
[main 303b194baca10bff9b96976f75cb846b2e621775](https://github.com/jedufa/emergence/commit/303b194baca10bff9b96976f75cb846b2e621775).
The latter revision added probes and changed no engine files. The changes and tests
described below refer to the repair tree accompanying this report. At test time these
edits were local-only / not verified on GitHub. This is a source review and local
regression record. Runtime qualification and historical replay require separate evidence.

## What changes scientific interpretation

* Use the original revision for historical replay. A mixed dropout field, a full active window,
  a rejected birth or a terminal upkeep debit can change every later event in a world.
  Preserve the old histories and label new runs by revision, stride, controller family,
  environment and intervention. Compare at the same tick and decision opportunity.
* A zero recurrent width describes the recurrent lanes. A fixed GRU still evaluates its
  feedforward path. Compare that control with a matched GRU, measure its full computation
  and report storage costs separately. A zero-width control alone cannot establish
  a memory benefit.
* The Python habitat lineage label intentionally chooses the smaller primary label,
  just like the native owner. Reconstruct ancestry with both parent IDs and both
  parent-lineage IDs. Counts of primary labels alone underestimate mixing.
* A WDL total of zero is meaningful only if the expected world ticks ran and the
  prefix has complete evidence. An absent generation row, an unsupported route or
  an unavailable controller bank must stop evaluation.

## Findings by audit ID

| ID | Disposition in this part of the repair |
| --- | --- |
| DEF-012 | Patch World, C3, the WDL oracle, the resident CPU owner and Architecture B now use the same static spatial mixing rule. The WDL manifest records `static_site_splitmix64_v2`. The seed and ordered coordinates determine the mask. Delayed resource and waste domains use distinct ordered name salts. Rates zero and one still bypass mixing. |
| DEF-022 | The public revision had removed the birth-only shortcut. Integrated CPU WDL execution now retains per-generation exposure, damage and qualification blockers across continuation, including report-enabled resumes. Invalid or incomplete evidence fails validation. Unsupported production mechanisms stop before advancing, as detailed below. |
| DEF-023 | Reproduction gates for candidates and viable mates now share the injury and scar flags, threshold precision and strict greater-than rule. Equality with the scar threshold remains eligible. Generation turnover has separate reproductive rules. |
| DEF-024 | A new event occupies the site for the delay and the full active interval. Retirement clears the cue and identity. The related MEM-MAX and prediction-demand windows have separate countdown and retirement regressions. |
| DEF-025 | The existing stride code applies perception and identity controls. Requests for live structural features requiring a fresh observation now fail on an actual stride greater than one, including direct overrides. Tests check identical masked inputs and effective temperatures. The stochastic schedules are described below. |
| DEF-026 | Tests exercise 1, 8, 9 and 10 local planes, including both physiological scalars. Malformed batches fail shape checks before mask writes. |
| DEF-027 | The public bank growth fix now has checks for packed and separate GRU banks, slot reuse, hidden memory and survival of an untouched neighbor. Lazy resumed controllers use their recorded family and bank. |
| DEF-028 | The simulation flag governs rest charging. Both tick loops charge and count each debit and death once, including the default deficit-to-health rule. Injury and scar recovery use independent streak thresholds even with charging disabled. |
| DEF-029 | Public guards cover dead attackers, nonfinite vital state, duplicate IDs and mismatched input lengths. Added preflight of Tier 3 scalar prices, maps and region identifiers before in-place grid writes. Attacks already attempted stay counted if the attacker dies later. |
| DEF-030 | The final movement price cannot become negative. The ledger records the effective cost. EED worlds receive no binary-food spawn. Biome and ordinary spawning honor drought exclusion and explicit density limits. |
| DEF-031 | Architecture B uses the expressed handling axis for capacity and impact. The standalone EED transition now accepts the successful occupant's local slot. A mixed fixed phenotype requires it. Tests deliberately oppose tile parity and occupant parity. |
| DEF-032 | Both Python loops resolve slot handles to biological IDs before choosing mates. Failed placement refunds parent energy, cooldown and reproductive state and releases only the failed newborn. Reserved sites remain unavailable. Native import and export translate grid identities explicitly. |
| DEF-033 | The chemistry fallback reuses the already drawn noise on a failed synchronization. A partially committed update cannot retry. The native recurrent, legacy backbone and fixed-MLP subclaims are separate from this runner repair. |
| DEF-034 | The public linked-controller guard prevents incompatible 0 ↔ 8 crossings. Tests force proposals in both directions and allow compatible width changes. An explicitly linked zero-lane GRU keeps its controller. Single-parent corridor selection terminates, and post-extinction IDs continue upward. |
| DEF-048 | The public Q10 mapping gives 410, 410, 410, 410 and 409 codes to widths 0, 8, 16, 32 and 64 across all 2,049 legal inputs. Negative or nonfinite sigma multipliers fail before meiosis and tape consumption. |
| DEF-049 | The grid still resolves collisions in ascending biological ID order. Swapping the input array no longer changes priority, but exchanging biological IDs can. Biome pricing uses the origin, while patch and Tier 3 adjustments use the destination. Preserve these conventions when matching controls. |
| DEF-050 | WDL footprint addition and checkpoint size arithmetic are bounded. Invalid ages fail before mutation. Exposure below a representable health decrement counts as exposure without damage credit. Both Python loops and Wave 1F reject unrepresentable maintenance dates before charging. A zero EMA coefficient preserves the preceding value. Legacy native owners have separate checks. |
| DEF-051 | The standalone EED binding checks device, extent, alignment and byte intervals for mutable tensors against state and inputs, including per-cell controls. Distinct storage objects with overlapping external buffers must also fail. |
| DEF-052 | The WDL seed fallback derives from stable generator state without a draw or a process-salted Python hash. Other RNG and continuation repairs have separate coverage. |
| DEF-053 | Corrected mutation-weather fixed values, fixture counts, linked mutation scaling, explicit zero controls, C1 draw reuse, reservation and founder placement at edges. Each birth keeps its own dispersal fields. Mixed controller transitions and Architecture B lifecycle reasons are described below. |
| DEF-054 | Tests cover sensor defaults, resumed policy probes, active banks and tracked family initialization. Reject nonfinite policy inputs and outputs before they can win a choice. Deliberate action masks are applied after raw-output checks. Preserve the configured memory ladder and the fixed-family control. |
| DEF-055 | Python post-action costs and resident upkeep settle depleted rows before birth. Maintenance records actual available energy. A shock duration includes its onset. The GridWorld gathering phase precedes combat. The CUDA full-evolution combat phase and action-0 balance are separate from this grid implementation. |
| DEF-059 | The WDL mask deliberately omits absolute time. Current and historical views of the same site share the same mask. Introducing time-varying sensor noise would define a new experiment. Other cross-cutting audit items are outside this WDL rule. |

## Boundaries for reproducing results

**CPU patch admission.** The source can describe a Genome V2 environment for another
backend. The CPU patch owner does not implement the complete V2 Q10 genotype,
trait expression, EED treatment and turnover in one integrated tick. The isolated
host-callable inheritance routine and the mate-only subroutine cannot supply those
missing transitions. Production readiness rejects these profiles, and unsupported
mate-required execution cannot fall back to an asexual birth. Re-enable them only
after comparing full per-tick state, costs, offspring, evidence and resumed state
against the corresponding reference. A successful CPU EED transition test covers
that transition alone.

**Identity and checkpoints.** Python GridWorld stores slot handles. The native grid
stores signed 32-bit biological IDs. Import and export now check the correspondence
using the live table and positions. The regression swaps slots 0 and 1 and includes
ID 90001. A contradictory old image or a missing WDL evidence prefix needs the
original run and revision to reconstruct it. The repair never guesses an identity
or fills in a missing result with zero.

**Controller families.** Mixed births can change family when the inherited width
crosses zero. A compatible donor supplies the controller. Without one, the new
family draws parameters from the tracked mutation generator in module order.
The Python linked profile copies one donor controller, so an incompatible width
proposal stays at the donor width. The separate native CPU diploid subroutine
requires fixed MLP and a mate. Its entry guard rejects mixed and GRU diploid
requests before any resident writes. No Python linkage equivalence is inferred
for that subroutine. Existing fixed-family runs remain fixed. On the legacy
ladder an exact midpoint rounds to the lower rung. A positive mutation rate uses
the bounded step probability `clip(rate / 4, 0.002, 0.05)`. Zero consumes the gate
draw and disables the step. At a rate of 0.001 the floor is eight times the
linear proposal. Changing that floor or the tie policy would change selection.

**Stride.** One tick uses the tracked Torch policy stream. At larger strides the
MLP samples once per planned tick from one observation. The GRU updates once and
repeats a macro-action. Both consume the tracked NumPy policy stream. The regression
matches all draws for one MLP and one GRU at stride three with zero logits.
Changing the stride changes both observation opportunities and randomness.

**Events and ecology.** Architecture B distinguishes no viable fertility (reason 12)
from no mate (4) on decision rows. Aggregate bucket 4 retains its combined
no-opportunity meaning for the existing fixed-width ABI. Both asexual and mating
controllers accept reason 4 without an event and reserve a failed event row
for each conception or gestation failure (5 or 6). Only the mating controller
also accepts 10–12. Host tests enumerate both reason sets and check the exact
capacity required by the flattened event preflight. Resource-specialist return
is a reward per completed gather even for the final partial unit. The energy-collected statistic
tracks gross return before the energy cap. Use actual balance changes for net
benefit. Altering the per-completion law needs a separately named comparison.

## Public RNG budget

The historical governance files were absent from the public tree. The new
[contract](../../governance/rng_budget_contract.json) and
[lock](../../governance/rng_budget_contract.lock.json) define
`public_engine_20261230_v1` from the present call sites. They establish a new
public baseline. They cannot authenticate a historical private budget, replace
a private receipt or establish equivalence with a historical RNG stream.

The unit is one tracked semantic draw. A vector operation counts its elements.
A generator may consume a different number of underlying words. In strict mode
an active public scope checks its declared stream and rejects nonzero changes
on any other tracked stream. Manual partial checks keep their named-stream
behavior. The owner resolves the runtime contract from the source or installed
package location, independent of the working directory.

| Public scope | Draw rule |
| --- | --- |
| Shock and spawn | Eight policy Python draws per shock evaluation. Spawn noise uses the mutation NumPy stream, zero or four elements per individual. |
| Chemistry and maintenance | Chemistry uses two policy NumPy elements per supplied row. Neither maintenance phase draws. |
| Drought and Phase E reporting | The drought step and both Phase E measurement steps permit no tracked draws. |
| C1 selection and mutation | One mutation Python draw per scheduled operation. The seven catalog operators declare two or three draws. Each of the five additional routing, development, gated and growth lanes uses two. |
| Recombination and inheritance | The C2 tape, diploid tape and Genome V2 tape use their requested counts. The linked profile uses exactly seven mutation Python draws. |
| Policy weights | Crossover and dense mutation use one tracked mutation Torch element per parameter element. Sparse mutation uses two. The CPU key in the declaration is bound separately to each parameter device using its actual element count. |

[Regression tests](../../tests/determinism/p0/test_public_rng_draw_budget.py)
enumerate the public scope labels and operator specs, verify the SHA-256 lock,
exercise exact and over-budget draws, check malformed contexts, and run linked
births with and without mutation. The mixed-device count test models the layout.
Its result alone cannot verify a physical CUDA generator.

## Evidence and outstanding checks

These are overlapping focused runs on the repair tree. Their counts cannot be
added to obtain a unique project-wide total.

| Scope | Observation |
| --- | --- |
| Delayed event substrates | 41 passed across delayed resource and waste, prediction demand and MEM-MAX. Eight focused failures had reproduced before the change. |
| WDL, C3 and factory checks | 156 passed, one extension-dependent skip and five exclusions detailed below. Rebuilt static and shared WDL oracle libraries twice and checked reproducibility. |
| Grid, specialist and EED reference | 47 passed. The CPU branch of the EED binding also matched all 100 tested state planes across ten transitions. Four invalid slot cases and five overlap cases raised without writes. This local extension used a throwing CUDA stub. |
| CPU Patch projection, preparation and compact reporting | 138 passed. Tests compare seven lethal exposures and 12.5 total damage through the complete CPU evidence and the GPU-format metric projector. The historical A04 stub lacks the required tick evidence. Its rejection is expected. |
| Recovery and native maintenance | 28 passed with the Wave 1F host implementation. The maintenance date `2^24 + 1` fails before debit because the existing floating-point plane cannot store it exactly. |
| Public budget and representative consumers | 209 passed across determinism P0, phases A, C and E, ESCAP7–8, RECOMB1 and packaging. Three hardware tests skipped. Two SafeBoundary tests were excluded on this branch and addressed by the checkpoint repair. All 13 previously missing-budget cases ran successfully. |
| More structural and inheritance profiles | 155 passed across ESCAP4–6, Genome V2 and public RECOMB1 inheritance, package survival and surface checks. One CUDA test skipped. |
| Native CPU execution | All 14 new owner tests passed on a development build. They cover mixed controller transitions and RNG state, width overrides and expressed upkeep, independent scar gates, nonfinite controls, unsupported birth modes, overflow, terminal depletion and live WDL continuation. This preceded the separate generation-jitter repair. |
| Architecture B | The host mate-plan executable and four flattened route tests passed. Standalone EED and an intermediate flattened WDL CUDA object compiled for sm_75. Final source compilation and actual device results must be recorded separately. |

A local development build of the CPU owner ran an 80-tick WDL patch with 64 founders,
192 committed births, 256 terminal live agents and 2.8000000417 damage. The old
`max_births_per_generation` option supplies a per-tick limit inside the native
microcycle. The count of 192 is cumulative. A separate 24-tick regression with
50% dropout compared two consecutive 12-tick intervals against a checkpoint export
and reimport between them. Both intervals had positive damage. Every final tensor,
all 316 metadata fields and the projected metrics matched exactly. This uses
the public checkpoint wrapper, preserving the generation call count and 16 policy
Python draws. Passing only the tensors and metadata to a fresh native constructor
loses that call history and leaves the draw count at eight. The wrapper also
refreshes the per-field digests. Both runs used a local development build and
do not qualify a deployed extension or establish Genome V2 support.

The historical A06 search asks for a seed that crosses an incompatible controller
boundary. Its failure to find one on the repaired engine is consistent with the
guard. The regression forces both proposed crossings and checks the resulting
controller directly, so its outcome does not depend on seed discovery.

### Limits

* LeakSanitizer cannot inspect processes under this environment's tracing mechanism.
  Separate ASan and UBSan runs with leak checking disabled passed the native WDL
  contract probe (11 cases) and CPU oracle sanitizer probe. Leak freedom is unverified.
* The public checkout lacks the C3 source audit manifest, machine audit artifact
  and budget reconstruction receipts. Three C3 checks require those inputs. The
  lifecycle-linear test references absent baseline and candidate diagnostic builders.
  The historical RECOMB1 campaign test imports an absent historical script.
* The host lacks a CUDA runtime device. No live GPU equivalence, performance,
  endurance, formal qualification or revision of past scientific findings follows
  from these source repairs. Preserve existing receipts and collect fresh results
  with independently admitted artifacts before relying on changed trajectories.
