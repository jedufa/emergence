# Engine defect audit · public reproductions

See the [repair register](../../docs/research/ENGINE_DEFECT_REPAIRS_20261230.md) for the current checks, historical comparisons and the separate host and physical GPU procedures.

Start with the [consolidated report](../../docs/research/ENGINE_DEFECT_DISCOVERY_AUDIT_20261230.md)
for the 59 finding groups. This directory provides **21 synthetic CPU probes**
covering the seven original claims and selected follow-up findings, plus a
comparison of three critical cases on two published revisions.

| Source | What you can use it for |
| --- | --- |
| [Earlier public source](https://github.com/jedufa/emergence/tree/286085064fa74be9385f2352a5de14bbede867b2) · [286085064fa74be9385f2352a5de14bbede867b2](https://github.com/jedufa/emergence/commit/286085064fa74be9385f2352a5de14bbede867b2) | The historical examples below use this tree. [Download the source](https://github.com/jedufa/emergence/archive/286085064fa74be9385f2352a5de14bbede867b2.zip) for inspection. |
| [Later public source](https://github.com/jedufa/emergence/tree/c7528808e907f85f4ba63c9e5ef6121244fda98a) · [c7528808e907f85f4ba63c9e5ef6121244fda98a](https://github.com/jedufa/emergence/commit/c7528808e907f85f4ba63c9e5ef6121244fda98a) | Includes subsequent repairs. See the [source manifest](https://github.com/jedufa/emergence/blob/c7528808e907f85f4ba63c9e5ef6121244fda98a/SOURCE_MANIFEST.json) and [engine repair commit](https://github.com/jedufa/emergence/commit/854cc6314f59095c4c2e94a573f662c4fdd1e73b). |

The original audit examined `97b923bcf71c51f7d0d5f4ff5d3c23de432c6aa6`
(local-only / not verified on GitHub). Its 185 files comprise 91 programs
and 94 captured outputs. This public selection adapts synthetic probes for
portable paths, isolated scratch space and public inputs. The original archive,
private source, captured outputs and compiled libraries remain private.

## Compare the two public revisions

Use a **full Git clone** for these commands. A source ZIP lacks the Git objects
needed to select historical versions. Run from the repository root on Linux.

```bash
git clone https://github.com/jedufa/emergence.git
cd emergence
python3 -IBS examples/engine_audit/check_critical.py --root . --revision before
python3 -IBS examples/engine_audit/check_critical.py --root . --revision after
```

[The comparison](check_critical.py) uses the Python standard library. It checks
a pinned digest of the selected files before importing the Python functions.
Exit zero means the observations matched the predictions for that revision.
The earlier revision is expected to exhibit the defects.

| Check | Earlier result | Later result |
| --- | --- | --- |
| DEF-002 · reachable mutation loci at threshold 8192, CPU model of the ordinary CUDA branch | 4 of 32, at loci 0, 8, 16 and 24 | 32 of 32 |
| DEF-004 · tracked identity changes when the second haplotype changes | v1 detects 0 of 16 | v1 still detects 0 of 16. The v2 function detects all 16. Check which API a consumer uses. |
| DEF-006 · Markdown retains top-level and nested world measurements and a 65-value series | All three details absent | All three retained |

The mutation calculation enumerates relevant bits of a draw. It does not run
a GPU or measure a live mutation distribution. The other checks call the
actual identity and report functions. The report check uses a synthetic
aggregate and stops before cleanup.

## Replay the historical examples

Use Python 3.14, Git, a C++20-capable `g++`, PyTorch and the
[CPU dependencies](../../requirements-cpu.txt). In an environment with these
dependencies installed, choose one of the following commands.

```bash
python3 -B examples/engine_audit/replay.py claims
python3 -B examples/engine_audit/replay.py A09
python3 -B examples/engine_audit/replay.py all
```

[The runner](replay.py) exports the earlier revision to a fresh temporary
directory and runs each selected probe in its own CPU process. It removes
scratch files on exit. Use the runner instead of launching the individual
files in a working checkout. Some probes assume old APIs, model historical
logic or write intermediate results next to their source. A completed probe
can report an expected error or a reproduced defect. Read the observations
before deciding which findings still apply.

| Claim | What the public probe exercises |
| --- | --- |
| [1 · Mutation](claims/v01_claim1_workhorse_mutation_prng.py) | Enumerates thresholds around 8192 and models the historical selector. |
| [2 · Genotype identity](claims/v01_claim2_trait_digest.py) | Checks signed traits and the second haplotype with a Python function and a small C++ projection. |
| [3 · Control restoration](claims/v01_claim3_science_controls_scratch.py) | Inspects historical restore calls and models scratch clearing. GPU overflow recovery requires separate verification. |
| [4 · Replicate seeds](claims/v01_claim4_seeds_and_wdl_dropout.py) | Compiles four worlds and compares native control rows. The earlier template produced four IDs and one distinct row. |
| [5 · Founder state](claims/v02_claim5_repro.py) | Builds a synthetic state and tests slot reuse. The CPU projection may reject UInt16 indexing. The fallback separately tests a constructed duplicate ID. |
| [6 · Report retention](claims/v02_claim6_repro.py) | Uses a synthetic executor and temporary report-only closeout to check whether arm measurements survive. |
| [7 · CPU and checkpoint behavior](claims/v02_claim7_python_repro.py) | Tests adapter calls with stubs, sparse agent IDs and checkpoint validation on temporary fixtures. |

Additional groups cover [GridWorld](A01), [identity and runner state](A02),
[metric projection](A04), [continuation seeds](A05), [memory inheritance](A06),
[policy and perception](A07), [ecology](A08), [birth provenance and memory
restoration](A09) and [control validation](A11). For instance, A09 compares
the production packer with the replay decoder for loci 0, 1 and 113.
Only locus 0 round-tripped in the earlier public source. All three
round-tripped when checked separately on the later source.

## How closely does the public source match the audit?

A path-by-path Git blob comparison with the audited commit found **1,243
identical files**, 82 changed files and 35 absent files in the earlier
public tree. This count covers 1,360 files selected for this comparison,
including engine, contracts, evidence and composition source, selected
Python tools, two fixtures and dependency metadata. It excludes unrelated
material and any uncommitted changes. The counts measure file identity only.

| Earlier public source | Match to the audit |
| --- | --- |
| [Workhorse CUDA](https://github.com/jedufa/emergence/blob/286085064fa74be9385f2352a5de14bbede867b2/engine/perf/cuda_full_evolution_v2/workhorse/native/full_evolution_workhorse_v2.cu), [recovery](https://github.com/jedufa/emergence/blob/286085064fa74be9385f2352a5de14bbede867b2/engine/perf/cuda_full_evolution_v2/workhorse/probe.py), [continuation](https://github.com/jedufa/emergence/blob/286085064fa74be9385f2352a5de14bbede867b2/engine/perf/cuda_full_evolution_v2/workhorse/continuation.py) | Identical |
| [Tracked identity](https://github.com/jedufa/emergence/blob/286085064fa74be9385f2352a5de14bbede867b2/emergence_contracts/exact_natural_source_state.py), [native reducer](https://github.com/jedufa/emergence/blob/286085064fa74be9385f2352a5de14bbede867b2/emergence_evidence/native/compact_reducer_state_v1.cpp), [checkpoint bundle](https://github.com/jedufa/emergence/blob/286085064fa74be9385f2352a5de14bbede867b2/engine/simulation/checkpoint_bundle_v2.py) | Identical |
| [Native control projection](https://github.com/jedufa/emergence/blob/286085064fa74be9385f2352a5de14bbede867b2/engine/perf/cuda_full_evolution_v2/science_native_world_runtime_v1.py) | Identical |
| [Main CUDA kernel](https://github.com/jedufa/emergence/blob/286085064fa74be9385f2352a5de14bbede867b2/engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu), [report writer](https://github.com/jedufa/emergence/blob/286085064fa74be9385f2352a5de14bbede867b2/eiel_composition/science_run_report.py) | Different. Cite the public revision for observations from these examples. |

These are engineering checks. They do not establish CUDA parity, replay
historical campaigns or confer Qualification. See the [research roadmap](../../ROADMAP.md#start-here).
