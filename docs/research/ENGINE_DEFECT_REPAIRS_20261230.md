# Engine audit repairs and limits on reuse

This is a development record. The original [audit](ENGINE_DEFECT_DISCOVERY_AUDIT_20261230.md), observations, qualifications and study outputs remain historical records. A successful replay of an old result answers a different question from the effect of corrected physics.

## Which revision was examined

- Starting public main [c7528808e907f85f4ba63c9e5ef6121244fda98a](https://github.com/jedufa/emergence/commit/c7528808e907f85f4ba63c9e5ef6121244fda98a) already contained [854cc6314f59095c4c2e94a573f662c4fdd1e73b](https://github.com/jedufa/emergence/commit/854cc6314f59095c4c2e94a573f662c4fdd1e73b) and [163290fdafcf4516253bd4b14de42c0c16b814e7](https://github.com/jedufa/emergence/commit/163290fdafcf4516253bd4b14de42c0c16b814e7). Several original failures had already been addressed.
- Integrated public source and [portable reproductions](../../examples/engine_audit/README.md) at [303b194baca10bff9b96976f75cb846b2e621775](https://github.com/jedufa/emergence/commit/303b194baca10bff9b96976f75cb846b2e621775). The earlier public export used for comparison is [286085064fa74be9385f2352a5de14bbede867b2](https://github.com/jedufa/emergence/commit/286085064fa74be9385f2352a5de14bbede867b2).
- The original workstation revision `97b923bcf71c51f7d0d5f4ff5d3c23de432c6aa6` is **local-only / not verified on GitHub**. The public reproduction guide records 1,243 identical, 82 changed and 35 absent files in a 1,360-file comparison. The 21 public cases do not contain the full private evidence set. Changes described below are relative to the integrated public source. Use the enclosing Git tree for the development code.

## Operational decisions

1. Preserve original evidence. Never convert historical labels in place, reuse an old native binary with changed sources, or join trajectories across simulation laws. Identify build, epoch, controls and observed population before pooling any rows.
2. Keep new CUDA science on hold until the new binaries pass the device checks on actual hardware. A syntax check, a host reference, and an installed ERG experiment each answer different questions. No service or installed artifact was replaced.
3. Keep the prior W32 source for explicitly pinned research. Production W32 uses [transition revision 2](../../engine/perf/cuda_full_evolution_v2/w32_transition_revision_2.json). Workhorse uses a separate revision and control layout. Use the correct independent model for each. The two populations are not interchangeable.
4. Retain the full run if required evidence, ownership, scheduling or release checks fail. Remove a hold through its authorized disposition procedure. An interrupted or unidentified prefix cannot be certified by the final row alone.
5. Exercise the corrected routes end to end before delta qualification. Record device and host builds, exact requests and seed ownership, effective controls, telemetry, independent comparisons, source revision and raw evidence. The original qualification applies only to its recorded scope.

## Defect-by-defect disposition

“Covered” means the listed behavior has an implementation or guard and a focused check in the public tree. “Device” requires execution on hardware even when host checks passed. “Partial” identifies an explicit remaining boundary, including grouped findings. “Absent” means that the named mechanism was unavailable in the public implementation. The last two categories remain open for the associated claims. The detailed registers cover the [native transitions](AUDIT_CUDA_CORE_20261230.md), [simulation](AUDIT_SIMULATION_20261230.md) and [persistence](AUDIT_CHECKPOINTS_20261230.md).

| Finding | Status | What changed or was verified |
|---|---|---|
| DEF-001 | Device | Workhorse delayed hazards can cause observable harm without a forced fixture. The independent small-world reference checks exposures and realized damage separately. |
| DEF-002 | Device | Independent mutation gate and coordinate draws, with threshold and locus tests including 8,191, 8,192 and 8,193. Old frozen positions are historical behavior. |
| DEF-003 | Device | Reapply and check the matching control ABI on restore and overflow recovery. Reject stale scratch and unsupported controls. |
| DEF-004 | Covered | New tracked identities use both signed haplotypes. Preserve V1 explicitly for old data and require raw alleles for conversion. |
| DEF-005 | Device | Zero pressure uses the configured nominal threshold. Bound the scaled threshold above the fee. Several intended treatments can still coincide. |
| DEF-006 | Covered | Preserve world results including nested attribution and long lists. When evidence cannot fit, refuse retirement. |
| DEF-007 | Covered | Decode historical Python random state as a bounded typed literal. Restricted component loaders and explicit trust for legacy diagnostics. |
| DEF-008 | Device | Separate diagnostic fixtures from projected founders. Check shape, population, owner IDs and sparsity including 17-agent starts. |
| DEF-009 | Device | Round fractional Q16 growth probabilistically. Check deterministic endpoints and measured frequencies. Carrying capacity remains integer. |
| DEF-010 | Device | Projected admission and runtime protect both parents' post-birth balances. Cost boundaries and raw controls have negative tests. |
| DEF-011 | Device | Bind projected streams and applied seeds. Intervention alone cannot define a replicate. Track distinct keys at the recorded tick, ordered seed words and founder/physical state counts. None alone measures independent outcomes. |
| DEF-012 | Device | Mix site and seed consistently in WDL dropout. Keep the same location mask over time. Compare key outcomes and reject invalid schedules. |
| DEF-013 | Absent | Public W32 rejects unknown intervention controls. The audited combined pre-gate and intervention path is missing. Do not admit or interpret combined G0–G9 evidence from that build. Recheck slot reuse and mutual exclusion at its actual provider. |
| DEF-014 | Covered | Derive retirement eligibility from sealed lifecycle records, physical membership, owners and release predicates. Recheck nested holds and required releases. |
| DEF-015 | Partial | Classify the published compact outputs and preserve unknown files. The audit does not enumerate every private filename, so a one-to-one inventory comparison remains open. |
| DEF-016 | Covered | Packed birth nibbles round-trip including odd indices. Malformed bounds still fail. |
| DEF-017 | Scoped correction | One native file describes one world, so index zero is correct on this route. Fixed a separate parent-state disagreement and checked all births in a four-world replay below. |
| DEF-018 | Covered | Independent byte layout and every policy and trait position checked against native and Python results, including the formerly unread haplotype. |
| DEF-019 | Covered | Bind payload hashes, metadata, WAL and bundle identity. Recheck trusted external pins and roll back late application failures. |
| DEF-020 | Covered | [Strict Python restore](AUDIT_CHECKPOINTS_20261230.md#def-020-follow-up-on-strict-python-restoration) propagates runner and metrics failures and rolls back nested lineage state. Verify replay boundaries and world hashes and preserve the original comparison log. |
| DEF-021 | Covered | Carry spatial drought state, maps, events and cooldowns across bundle resumes. |
| DEF-022 | Partial | Reject unsupported native CPU Patch combinations before simulation. Supported WDL paths preserve damage, exposures and complete continuation prefixes. An unsupported adapter still needs implementation before use. |
| DEF-023 | Device | Apply scar constraints to parent eligibility and asexual admission, with resident birth checks. |
| DEF-024 | Covered | Preserve the full active interval after a delay and clear expired state. |
| DEF-025 | Covered | Stride paths respect masking and identity. Reject unsupported policy routing and protect stochastic draw schedules. |
| DEF-026 | Covered | Cover every local channel, physiology and malformed partial batches. |
| DEF-027 | Covered | Preserve recurrent state on growth and remove stale state on slot reuse. Reject a missing live pack. |
| DEF-028 | Covered | Respect simulation-level rest charging and avoid duplicate charges. |
| DEF-029 | Covered | Check identity, occupancy, finite values and liveness through combat and harvest. Exercise sparse physical IDs. |
| DEF-030 | Covered | Clamp excessive movement discounts at zero. |
| DEF-031 | Device | Apply EED phenotype before handling. Use the actual occupant for mixed profiles. A physical CPU owner was compared with the Python planes. |
| DEF-032 | Covered | Refund failed births and check the biological parent and site on each runner path. |
| DEF-033 | Device | Separate recurrent readout and persistence, divide density once, validate pointer extents, reuse chemistry draws, count actual mutation changes and retain RNG progress. |
| DEF-034 | Covered | Exercise linked memory-width transitions, extinction and the one-parent reproduction case. |
| DEF-035 | Partial | Projected W32 defaults use compass occupancy, addressed conflict ordering, randomized maximal scores and symmetric jungle. The scalar diagnostic and pinned studies retain specified conventions. No blanket absence of bias is claimed. |
| DEF-036 | Device | Bound slab arithmetic, handle publication errors and drain outstanding asynchronous copies before releasing memory. |
| DEF-037 | Device | Bill and log at the final site after movement resolution including a blocked attempt. |
| DEF-038 | Device | Projected balanced transfer gives the child twice the parental fee. A deliberately disabled transfer flag and frozen old experiments require separate labels. |
| DEF-039 | Absent | Reject extra public control and seed fields. The raw focal-group array ABI is missing. Public W32 validation cannot certify that separate buffer. |
| DEF-040 | Device | Validate scalar, projected and raw control bounds before use. Zero-step and saturated alleles cannot establish a changed genotype. |
| DEF-041 | Device | Protect committed events on a failed later birth, clear stale events, check UID frontiers and compare controlled split runs. |
| DEF-042 | Device | Version the addressed simulation streams and bind them at resume. Verify known alias cases and address separation. Finite-width streams can collide. |
| DEF-043 | Covered | Reserve observed and pending peaks under the lease lock for each physical device. Reject unknown capacity and undeclared lanes. Resolve the legacy B1024 presentation alias. |
| DEF-044 | Device | Reject direct drains incompatible with compact capture. Check snapshot rollback and publication order. |
| DEF-045 | Partial | Enforce strict bounded reports, tracked-ID mode, nonzero mutation counts and resource aliases. Compare signed midpoint polarity in the bank analysis. The private intervention code is absent. |
| DEF-046 | Device | Check tensor ownership, streams, device selection and launches on diagnostic CUDA routes. |
| DEF-047 | Device | Align stable activation arithmetic, gain, REST residual order and pruning order. Test adjacent logits and cancellations. |
| DEF-048 | Device | Check mutation widths, nonfinite scales, Q10 endpoints and explicit zero controls. Distinguish the old discrete ladder from new draws. |
| DEF-049 | Design boundary | The GridWorld serial movement order remains an observable model assumption. Do not transfer a fairness conclusion from the revised W32 lottery. |
| DEF-050 | Partial | Harden legacy slot lifetimes, arithmetic, radius, observation normalization and recycled state. The individual native variants require separate execution coverage. |
| DEF-051 | Partial | Harden overlap, alignment, launch, reduction, twist-boundary and mapped-row checks. Some hardware routes require separately built artifacts. |
| DEF-052 | Partial | Reject unknown streams, version seed derivation and bounded selection, preserve historical replay. A continuation can legitimately restore its keys from a checkpoint. No universal uniformity claim across legacy draws. |
| DEF-053 | Partial | Guard zero overrides, linked inheritance, reservation, operator selection and event accounting. Keep explicit lineage and developmental conventions separate from mechanical repairs. |
| DEF-054 | Partial | Check policy scalars, lazy controllers, channel masks, live storage, operator order and stochastic stride. Some capacity and memory-cost choices remain design questions. |
| DEF-055 | Partial | Prevent postmortem effects, correct food, charge and shock paths, document the zero-net basal rest law. A different basal metabolism requires an explicit ecological comparison. |
| DEF-056 | Device | Harden atomic saves, recovery and streamed/native checkpoint failure paths. Recheck device-specific failure handling. |
| DEF-057 | Partial | Add signed diploid distance, actual observed exposure funnels, unknown denominators and bounded provenance. No reconstruction of histories from absent rows. |
| DEF-058 | Partial | Reject malformed source banks, addresses, nonfinite state and invalid arithmetic on the covered paths. Include no-op and recurrent boundary cases. Broader hardware validation remains. |
| DEF-059 | Partial | Count compact frontier files, fix recurrent rounding and document the static WDL mask. The private population-structure, group-label and candidate-attribution interfaces are unavailable. |

## Integration checks beyond the original reproductions

- A full simulation runner records its mutation seed derivation on the live configuration. The native Patch classifier now checks the two supported versions and rejects disagreement with the random stream owner. It accepts a pre-run configuration without a bound version.
- CPU comparisons now count the Python reference generator’s 32-bit words from the same import boundary as the native owner. This captures rejected draws and completed blocks independently of the final cursor. The reference counter is separate from semantic budgets. Reimporting a standard Python random state alone cannot recover prior draw counts.
- The 32-generation Flat and Patch comparisons then exposed a generation penalty that survived its reset. Clear drive jitter alongside volatility for live rows at the first tick of a generation. Carry forward the previous delta for the first difference. Preserve episode statistics and the counters on partial resumes. The host sanitizer probe exercises both lifetime and generation-local values.
- Compiling the older phased and stackless CUDA controllers exposed a birth-plan field ordering problem and a missing output in both call sites. Supply survival at the end of the plan. These two callers request only the sorted agent IDs. They have no post-birth slot plane and must preserve pre-action order. The other callers still emit the full pair of IDs and slots. Device verification now also builds these objects and the persistent controller.
- The native birth reducer distinguishes a missing opportunity from a failed, emitted birth. Conception and gestation failures can occur in either mating mode. Preserve the archived format for old callers. This affects the resident compact path when enabled. The ordinary direct allocator can run without those compact planes.
- The controlled host screening of the integrated public cases completed 14 programs. Seven stopped at validation or because a rejected case produced no publication. These are diagnostic outcomes. Compare the observed fields, refusal reasons and positive controls individually. The 266 focused science request, capture and execution tests passed in a separate run.

## What the historical evidence supports

**Portable counterexamples.** The 21 public cases ran on the earlier export. Some cases intentionally call an old API, print a historical formula or submit an invalid record. Their exit codes alone are not a pass rate. Two runs of the [critical comparison](../../examples/engine_audit/check_critical.py) distinguish 4 of 32 reachable positions from 32 of 32, and zero of 16 detected second-haplotype edits from 16 of 16. The retained report comparison checks all 65 values. A screening pass on the repair tree also found that old probes can stop early on incomplete generation metadata, invalid masks, malformed founder width, inconsistent recurrent storage, negative rates, missing disposition authority and unsupported native ownership. Separate valid controls exercise the corresponding positive paths.

**Hereditary evidence.** For seed 1021, the native sink emitted 47 births in each of four worlds. Matching by biological world and event yielded zero wrong-world rows. Before correction, parent-state links differed in 35, 41, 36 and 33 births respectively. After tracking the last observed parent state and clearing recycled slots, all 188 rows matched. An unobserved state remains null. A single native file has a one-element world dictionary whereas a combined reference file has four entries. Changing the native index without changing the dictionary would have introduced a new error.

**September W32 studies.** The published selection example has input SHA-256 `22c0859df66c4af6930c7e11e2cf17510e0e219f3fe30a8ccafd72699b98997f`. The 1,024 requested rows use eight seed values. Grouping by seed, effective pressure transition and enabled mutation step yields 696 nominal groups under the old law and 504 under the new one. With nominal threshold 100 and parental fee 30, the pressure sequence used to produce 1, 12, 25, 50, 75, 100, 125 and 150. It now produces 100, 31, 31, 50, 75, 100, 125 and 150. Onset is irrelevant when the two threshold levels coincide. The original unit growth step times 52,429/65,536 rounded down to zero. Under stochastic rounding the expectation is about 0.8 before terrain, capacity and waste. These calculations are for design review. They do not measure exposure, independence or success.

**Which studies need another comparison.** Do not reuse the original B1024 confidence intervals or pool identical worlds from the affected locus112, RI atlas or rescue analyses. Preserve matched counterfactuals within blocks, recover actual founder, field, tick-key and output identities, report missing blocks and redo inference across independent assignments. Recompile treatment windows and replay matched originals under the revised law to measure the effect on outcomes. The public tree lacks the original private request and execution inventories needed for that calculation. No revised effect size is assigned here.

The original 14 source-state banks cannot be reconstructed from their old tracked IDs. For each available raw bank, use the stored file hash, semantic bank digest and the original explicitly selected policy and trait loci with `python -m examples.engine_audit.reconcile bank --help`. This produces a separate mapping, retaining one-to-many splits. Signed diploid distance compares paired alleles per locus while the full genome ID preserves phase. A signed sum of minus one has midpoint zero under truncation toward zero. Do not silently substitute the V2 identity into an old participant list.

**D2, D4, D5, EIMF and Autopilot.** These names cover different execution paths. The [six-row study](SIXROW_SELF_CONNECTIONS_1024_CAUSALITY_20261229.md) uses a pinned W32 source, its own founder creator, self-loop overlay and controller storage. Both its host and device entry points set balanced transfer and symmetric jungle. Its controls specify threshold 60, fee 30, unit pressure and unit resource multiplier. The generic historical 80-energy child and the sub-unit growth failure cannot be inferred merely from that shared filename. The controller still sees the historical feature layout and ordering. The shared Duet adapter also pins the old kernel. A serial-versus-device comparison there would test consistency of the old rule.

The [native timing note](../../examples/research/duet/autopilot/lifetime/d2/colonies/shifts/confidence/timing/native/README.md) records a different engine digest. Reconcile those ERG receipts separately. For D4 identify the executed ecology and dropout law, active window, charging and handoff from the particular producer. Rerun prior short-window WDL studies under the intended duration. For EED reports compare the handling switch, not just the presence of a configuration key. Exclude native CPU WDL summaries from cross-backend inference when the reported counters were placeholders. The [prospective D5 study](../../examples/research/duet/autopilot/lifetime/pairing/PROSPECTIVE.md) describes a separate CPU path. EIMF classification and Autopilot orchestration do not retroactively restore missing observations. Recompute the affected metric from source rows when available and record unknown exposure otherwise. These decisions preserve the historical observations without promoting them to evidence for a new law.

### Reproducing the published survival comparison

The added CPU replay rebuilt the six-row source with GCC 13 and verified the four published 288-tick digest prefixes. It then ran both configurations for all 1,024 original origin assignments to a 4,096-tick limit. Every reported survival count and paired win, tie and loss count matched at all six checkpoints, including extinctions.

| Tick | Without self-loops | With self-loops | Only with | Same survival status | Only without |
|---:|---:|---:|---:|---:|---:|
| 0 | 1,024 | 1,024 | 0 | 1,024 | 0 |
| 256 | 1,024 | 1,024 | 0 | 1,024 | 0 |
| 512 | 818 | 971 | 183 | 811 | 30 |
| 1,024 | 532 | 741 | 331 | 571 | 122 |
| 2,048 | 491 | 718 | 348 | 555 | 121 |
| 4,096 | 75 | 156 | 136 | 833 | 55 |

The terminal gap was 81 assignments, or 7.91 percentage points. The source digest matched the study at `e9ee963e04ed66dcba91a709dd19479719a8d2cc7995b65e378fe601766a8ca4`. For future comparisons the new CPU replay produced SHA-256 `3fa1e286b4011419530638c67ac2bd82c04fc491319942d55c393bc775af2bb4` over the ordered binary state digests, in origin, tick, then off/on order. That aggregate was generated here. The old report contains no such full digest for comparison. This result measures reproducibility of reported survival under the original source. It neither repeats the full ablation experiment nor establishes general learning or the survival effect under revised physics.

### Direct checks on the repair code

- Ran all 15 standalone host programs under AddressSanitizer, UndefinedBehaviorSanitizer and the float conversion check with leak detection disabled. One stale 28-column settlement fixture was updated to the 31-column producer layout. The test also requires rejection of the old width and separate per-cell lineage state. The independent W32 physiology model checked 72 ticks in six worlds, with 1,024 sites and 40 initial agents per world, under its no-birth controls. The model omits delayed hazards and jungle.
- Compared two million floating-point samples against a double-precision reference for recurrent activation. The permanent check allows one single-precision step. The CPU and GPU still require a physical comparison on adjacent action scores. Changes to reproducible CPU build receipts describe the rebuilt development implementation only.
- Compared checkpoint and receipt behavior on host, including terminal restores with no new dispatch, detached schedules, settled publication, deliberately incomplete or resealed histories, and a fresh owner. A restored branch can lack original founder observations. Such a count stays unknown. It cannot be supplied by a later state.
- The focused release checks include invalid-input controls, budget enforcement, replay and lifecycle retirement. A full history scan and release validation are required for publication. Test sets overlap. Do not combine counts across invocations.

## Running the checks

- Use the repository CPU environment and the [pinned comparison procedure](../../examples/engine_audit/README.md). Run the original replay probes in disposable exports. Preserve error outputs as well as successful runs.
- Run `python -m examples.engine_audit.reconcile selection` to reproduce the threshold groups and `python -m examples.engine_audit.replay_sixrow --panel --workers 3` for the CPU survival comparison. Without the panel switch it checks only the four state prefixes.
- Run `python -m examples.engine_audit.verify_host --cuda-include "$CUDA_HOME/include"` with the host compiler and toolkit headers. The executable probes use AddressSanitizer, UndefinedBehaviorSanitizer and float conversion checks. The command accepts `--without-leak-check` for traced hosts where LeakSanitizer cannot attach. Record that limitation.
- Run `python -m examples.engine_audit.verify_device --preflight` on an authorized idle GPU workstation. From a clean checkout use `python -m examples.engine_audit.verify_device "$NEW_PRIVATE_DIRECTORY"` with a fresh external directory. Allow ordinary device admission to control access. The command builds W32 and three Workhorse backends, checks additional native paths, and repeats the selections under memcheck and racecheck. It requires successful case evidence, checks sanitizer summaries and stores machine-specific records outside Git. Keep any failed or skipped comparison open. A passing run still needs representative use and separate qualification.
- Run `python -BS -m tools.eiel assist regress --changed 303b194baca10bff9b96976f75cb846b2e621775 --brief --logs "$NEW_LOG_DIRECTORY"` and the normal release checks. Keep old expected failures and exclusions visible.
