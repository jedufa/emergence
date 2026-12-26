# Reproductive competition, compatibility, and isolation

## Reproductive isolation with group-resolved observation · September 2026

**Decision `SPECIATION-D — TEMPORARY_FRAGMENTATION_ONLY`** · `EIEL_EMERGENT_REPRODUCTIVE_ISOLATION_CLOSURE_B1024_20260902`

The follow-up supplied the grouping and candidate-stage observations missing from the first atlas. It ran 1,024 worlds to tick 100,000, covering 102.4 million world-ticks with zero dropped records. The group rule used connected components at normalized Hamming distance ≤0.05 across a 288-byte state, with a minimum group size of 16. The persistence rule required at least 20,000 consecutive observed ticks across at least four frozen snapshots and two distinct viable groups.

| Arm | World count | Terminal survivors | Worlds with multiple observed groups | Persistent isolation |
| --- | ---: | ---: | ---: | ---: |
| E0 | 224 | 63 | 224 | 0 |
| E1 | 224 | 224 | 224 | 0 |
| E2 | 224 | 224 | 224 | 0 |
| E3 | 224 | 224 | 224 | 0 |
| E4 | 128 | 128 | 128 | 0 |
| Total | 1,024 | 863 | 1,024 | 0 |

No arm produced an evaluable persistent strong-isolation case. E3 used a fixed-torus movement-cost proxy. The initial September atlas reached the same total world-ticks but lacked group partitions and group-attributed denominators, leaving its separate decision at `SPECIATION-H — EVIDENCE_INSUFFICIENT`. The two assessments were kept separate.

[Read the retained atlas results](reports/reproductive-isolation-atlas.md).

**Sources** · The retained *Reproductive isolation observation closure and atlas rerun* and *Emergent reproductive isolation atlas B1024* reports. Request SHA-256, respectively, `875ceea1bf3ab5961ce89608403f18d930b51bf523485b11876ff991ec47b07a` and `18f8ecdb593ffd1bdde5dc86f76c4ff3ef52fa3925cc526d795e31592269e0ca`.

## Action and polarity interventions · 2 September 2026

**Decision `GATE-H — EVIDENCE_INSUFFICIENT_FOR_CANDIDATE_STAGE_DECISION`** · `EIEL_ACTION_POLARITY_CAUSAL_DECOMPOSITION_B1024`

The 1,024-world run evaluated controls through tick 5,000 with zero dropped records. Under the frozen synthetic interventions, isolated action equalization produced zero births and zero terminal survivors in both donor-incompatible directions. Polarity neutralization restored population-level reproduction and terminal viability in all four tested backgrounds.

| Donor direction | No intervention | Action equalization | Polarity neutralization | Both interventions |
| --- | ---: | ---: | ---: | ---: |
| A · mean births | 0 | 0 | 29,693.844 | 29,248.688 |
| A · survivors | 0/64 | 0/64 | 64/64 | 64/64 |
| B · mean births | 0 | 0 | 29,236.875 | 29,472.875 |
| B · survivors | 0/64 | 0/64 | 64/64 | 64/64 |

The compact output lacked the authenticated direction-specific focal endpoint needed to classify candidate-stage rescue. The population result is bounded to the tested controls and backgrounds.

[Read the reanalysis results and frozen identities](reports/action-polarity-reanalysis.md).

**Sources** · Campaign report `EIEL-DOC-002539` and decision reanalysis `EIEL-DOC-002540`. Request SHA-256 `b676cfc6d29f5da9644fce376b350a28066a8add6be64c0e8357c20ff97c2962`.

## Candidate formation in the native route · 2 September 2026

**Decision `PREGATE-A`** · `EIEL_NATIVE_PRE_GATE_COMPATIBILITY_DECOMPOSITION_B1024`

Policy/action availability was the earliest replicated material stage in the observed candidate funnel. The matched observation-on/off check preserved the tested trajectory. The B1024 campaign completed at tick 5,000 with zero drops in the native and candidate streams. Candidate, attempt, and committed-parent counts reconciled. The companion mechanism audit identified effects from action, energy, occupancy, polarity, and tie-breaking. Locus 112 supplies the expressed polarity sign through trait 0, and candidate selection depends on the concurrent state of both agents.

**Sources** · *Native pre-gate compatibility decomposition B1024 final report* and *Recipient compatibility mechanism map final report*. Pre-gate result certificate identity `7355d517373bea06016fdfdce41f33417ec80f2aa70ea1364f99ead2f6daa787`.

## Locus-112 edits, local rescue, and compatibility · 1–2 September 2026

| Campaign result | Observation and scope |
| --- | --- |
| `L112-A — CAUSAL_TRANSFERABLE_EFFECT` | Reciprocal exact replacements changed matched direct reproductive outcomes in the two tested source backgrounds. Edited arms registered zero parent events despite nonzero eligibility. Matched native counterparts reproduced. |
| `L112COMP-E — BACKGROUND_DEPENDENT_UNIT_EFFECT` | A paired unit-effect contrast crossed its meaningful threshold in one of two backgrounds. The outcome and contrasts differ from the causal-background campaign. |
| `RESCUE-E — NO_LOCAL_RESCUE` | No tested pair of locus 112 and a neighboring locus, or the full 112–119 block, produced positive reproductive rescue within the frozen ecology. |
| `MATE112-H` → `MATE112-E — BACKGROUND_DEPENDENT_COMPATIBILITY` | Initial matrix and V2 decisions withheld classification. Reanalysis of V2 with directed mixed-native matched controls supported a background-dependent effect. The original classification remains part of the record. |
| `MATE112REP-A — RECIPIENT_BACKGROUND_COMPATIBILITY_REPLICATES` | Two further backgrounds reproduced the recipient-background pattern. The result covered four of four tested backgrounds including the first two. |

All interventions used synthetic, exact edits. These tests ground mechanism claims within the named source panels, designs, runtime and endpoints.

**Sources** · The Locus-112 Causal Background, Compatibility, Compensatory Rescue, Mate-Compatibility V2 decision reanalysis, and Independent Background Replication final reports. Independent replication certificate identity `b23173d3a0f5d70297166da42b29900fe27149c3059a5c1850ab932cdb48e59e`.

## Reciprocal directional evolution · 31 August 2026

**Decision `EVOLVE-CAUSAL-E — FOCAL_STATES_LOST`** · `EIEL_RECIPROCAL_DIRECTIONAL_EVOLUTION_B1024`

The EVOLVE closeout records the entry `GENCOMP-A` result for the exact mixed arm, with A having a higher direct reproductive rate in 256 of 256 worlds. An earlier GENCOMP attempt had separately closed with an evidence-integrity limitation (`GENCOMP-F`). In EVOLVE, all 768 mixed worlds showed higher direct reproductive rates for A. Pooled rates were 0.1893450 for A and 0.0205669 for B. A's focal identity was absent at all measured ticks from 1,000 onwards. At tick 100,000, 25 of the 768 worlds still contained a focal identity, all B. The preregistered directional population shift was not demonstrated. A reciprocally B-favored ecology had not been established, and the recombination-off arm went extinct.

[Read the retained rate and frequency tables](reports/directional-evolution-trajectories.md).

**Sources** · EVOLVE final report `EIEL-DOC-002529` and earlier GENCOMP status `EIEL-DOC-002533`.
