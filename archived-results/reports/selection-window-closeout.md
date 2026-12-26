# Selection Window B1024 closeout

Public excerpt of the 28 August 2026 Selection Window closeout. See the [ecology and selection report](../ecology-and-selection.md#selection-window--28-august-2026) for the scientific decision.

Source report SHA-256 `d4b74c02887bdad1db03cacc2272d007aa2d954b288be1350cfe99d924eb3afc`.

## Results

- 128 factorial cells × 8 paired seeds = 1,024 logical worlds; one physical B1024 carrier; no stitching.
- Classification: 38 P0, 8 P3, 82 P4, 0 P1, 0 P2, 0 P5.
- Scientific decision: `SELWIN-C`; no adaptive selection window was demonstrated.
- All no-pressure controls were viable (16/16 P0 cells). Very weak pressure was also P0 across all factors.
- High, severe, and moderately-high pressure were extinction operators in every cell; the intermediate region was mostly P4 with a small P3 band.
- RAMP plus baseline mutation improved survival in a narrow intermediate region, but no cell met the frozen stable-selection threshold: the largest viable-cell mean absolute strategy birth-share effect was 0.000014976, versus the required 0.05.

## Provenance and limits

The carrier completed with `execution_result=SUCCESS`, `dropped_record_count=0`, 15 snapshots, and 1,576 dispatch segments. The completed carrier used the declared ACS0/synchronous checkpoint deviation in the Baseline receipt; it is not ACS2 evidence. The current analysis used the development-only native fused reducer from commit `b3f42e3cb689de6d1b49e60d9a9bc52862b224d0`; its full-capture engineering reference passed exact Python parity on its retained benchmark, but no independent second full Python reduction of this capture was completed. The human wrapper's post-GPU reducer tail timed out; the sealed capture was reduced offline and the canonical run root remains successful.

No production, benchmark qualification, PREQUAL, QualPrep, or formal Qualification claim is made.
