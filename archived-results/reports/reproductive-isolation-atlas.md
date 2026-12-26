# Reproductive isolation observation-closure atlas

Public result excerpt of the September 2026 observation-closure rerun. The retained report was migrated on 11 October 2026. A complete historical source and environment identity was unavailable. The [campaign overview](../lineage-and-reproduction.md#reproductive-isolation-with-group-resolved-observation--september-2026) records the relationship to the first atlas.

Source report SHA-256 `52557991acf5c2f27058ce13facc4e9bc66bb92a8d88ce6165b02fa0d389e773`.

## Results

Worlds: 1024
Horizon: 100000
World-ticks: 102400000

Grouping rule: exact 288-byte normalized Hamming <= 0.05; connected components; minimum group size 16; founder role and polarity excluded.
Persistence rule: >=20000 consecutive observed ticks, >=4 frozen snapshots, two distinct viable groups, and frozen RI evaluation.
RI metric: RI_ij = 1 - between-group reproduction/candidate rate / matched within-group reproduction/candidate rate; positive denominators only.
Isolation classification: SPATIAL_ONLY / COMPATIBILITY_ISOLATION / MIXED_SPATIAL_AND_COMPATIBILITY / NO_ISOLATION / INDETERMINATE.

By arm E0-E4:
| Arm | Surviving | Multi-group | Persistent | Strong RI | Near-complete RI | Spatial-only | Compatibility | Mixed | Coexistence | Replacement | Median RI | Max RI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | 63 | 224 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | None | None |
| E1 | 224 | 224 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | None | None |
| E2 | 224 | 224 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | None | None |
| E3 | 224 | 224 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | None | None |
| E4 | 128 | 128 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | None | None |

Overall:
- multi-group worlds: 1024
- persistent RI worlds: 0
- stable coexistence: 0
- lineage replacement: 0
- median time to split: 0.0
- median split duration lower bound: 0.0
- maximum split duration lower bound: 0.0

Cross-group candidate suppression: None
Cross-group reproductive suppression: None
Hereditary divergence: {'count': 0, 'min': None, 'median': None, 'max': None}
Polarity association: {'count': 0, 'min': None, 'median': None, 'max': None}
Spatial overlap: {'count': 0, 'min': None, 'median': None, 'max': None}
E3 boundary: fixed-torus movement-cost proxy; not literal regional topology or geographic isolation.

PRIMARY DECISION: SPECIATION-D — TEMPORARY_FRAGMENTATION_ONLY
Secondary mechanism classification: NOT_APPLICABLE_NO_PERSISTENT_STRONG_RI

Comparison to prior SPECIATION-H atlas: The previous atlas remains a valid separate technical/scientific context run. Its SPECIATION-H decision was observation insufficiency, not a negative replicate; the fresh rerun adds group-resolved RI observations without pooling prior raw rows.
Observation sufficiency: SUFFICIENT
Dropped records: 0
Integrity: authenticated complete disjoint world coverage, exact snapshot schedule, per-world population reduction digests, and campaign aggregate digest passed.
