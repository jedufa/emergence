# Continuation Handover — Emergence EIMF Three-Week Campaign

29–30 December 2026 · Campaign branch: `research/eimf-3week-20261229`

## 1. Verified Git Provenance (Public vs Local)

The campaign at [`6026948c23095a865e480fd8653d84839681cb0d`](https://github.com/jedufa/emergence/commit/6026948c23095a865e480fd8653d84839681cb0d)
combined the public base [`c76f6a93c289eddd3efb2302fde87df9827e9253`](https://github.com/jedufa/emergence/commit/c76f6a93c289eddd3efb2302fde87df9827e9253)
and the retrospective studies at [`03db892aa48b45b4d8e94f6d54ddc7ab00275df1`](https://github.com/jedufa/emergence/commit/03db892aa48b45b4d8e94f6d54ddc7ab00275df1).

To verify that the campaign is included in GitHub main, run the following
from a public clone with GitHub as `origin`.

```sh
git fetch origin main
git merge-base --is-ancestor 6026948c23095a865e480fd8653d84839681cb0d origin/main
```

Keep private evidence archives, ZIPs, and Git bundles outside public Git refs.

## 2. Delivered Code, Docs, and Inventories

- **Week 1:** `examples/research/duet/eimf/retrospect/d2/{decompose.cpp, decompose.py, test_decompose.py, DECOMPOSITION.md}` (`retrospect decompose`, `retrospect decompose-algebra`).
- **Week 2:** `examples/research/duet/eimf/{experience_seeking.py, test_experience_seeking.py, EXPERIENCE_SEEKING.md}` (`eimf experience-seeking`, schema `v2` with controller-sham twin, non-lethal controlled exposure, and evolved-pair battery).
- **Week 3:** `examples/research/duet/eimf/retrospect/{ecology_followup.py, test_ecology_followup.py, discover_scale.py, test_discover_scale.py, mechanisms_inventory_v1.json, MECHANISMS_INVENTORY.md, INGREDIENTS_LEDGER.md}` (`retrospect ecology-followup`, `retrospect discover-scale`).
- **Final Reports:** `examples/research/duet/eimf/retrospect/{CAMPAIGN_REPORT.md, CONTINUATION_HANDOVER.md}`.

## 3. Sealed Receipt Digests (Private Evidence Package)

| Artifact | SHA-256 (internal envelope or file) |
| --- | --- |
| Baseline 13-study batch (`summary.json`) | `7c3f95043b2196ff4ac48754c9b867ef2e342c11b7f2453929bf3c8774883161` |
| Week 1 algebra (`decompose_algebra.json`) | `321d8e74633487a43c31c1fabfbfe8af07292f8516535f786f68d8b3c905bc85` |
| Week 1 Pilot64 (`decompose_pilot64.json`) | `802626c671e0683185cfeb0fe54aa9927c3ce78ad389cc46094c4320a0af9643` |
| Week 1 Fresh768 (`decompose_fresh768.json`) | `d260c9e164e7fd116163d6f0607ccfed464080ce6feb9b9068d68190ab230658` |
| Week 2 battery v2 (`experience_seeking.json`) | `481152410d74e6f991900ea1f1434b346a57859e4900be0d09f0355d2237e265` |
| Week 3 5-regime follow-up v2 (`ecology_followup.json`) | `e3c372989aaeba24dc1793267d507bca2f50034ede2928e6e7866a07f37edb14` |
| Week 3 eight-row `9300204` (`eight_9300204.json`) | `df430bf855f9dff2d08dba190154e5671a463b7b0e20112c56f013468ea2b3d1` |
| Week 3 eight-row `9300249` (`eight_9300249.json`) | `53fedc881d43ae7cd71fff7b27df5c5d3b3668bcadd6df25cb19ffbdce71e73c` |
| Autopilot lifetime demo (`autopilot_lifetime_demo.json`) | `29eb93f9bae29cdeaedf0e9d9886db854021822b2aa2f07213713edcccb630c1` |
| Week 3 data-driven inventory v2 (`mechanisms_inventory_v1.json`) | `cbd555e92db799df826214defbedad394a2c78ff05eeb84d2e6c4c2fdb937402` |

## 4. Exact Deterministic Replay Commands

```sh
python3 -BS -m unittest discover -s examples/research/duet/eimf/retrospect -t . -p 'test_*.py'
./tools/bin/emergence-python -m pytest -q -o addopts='' \
  examples/research/duet/eimf/test_signed_schedule.py \
  examples/research/duet/eimf/test_sixrow_accessibility.py \
  examples/research/duet/eimf/test_native_confidence.py \
  examples/research/duet/eimf/test_selfloop_history.py \
  examples/research/duet/eimf/test_experience_seeking.py
python3 -BS -m examples.research.duet.eimf retrospect decompose-algebra --fresh-receipt "$E/receipts/fresh.json"
python3 -BS -m examples.research.duet.eimf retrospect decompose --mode fresh --count 768 --reps 16 --jobs 8 --inheritance both
python3 -BS -m examples.research.duet.eimf experience-seeking --episodes 64 --origins 128 --ticks 1024 --pop-size 64 --fresh-receipt "$E/receipts/fresh.json"
python3 -BS -m examples.research.duet.eimf retrospect ecology-followup --origins 128 --ticks 1024
python3 -BS -m examples.research.duet.eimf retrospect discover-scale --evidence-dir "$E" --week1-dir "$W1" --week2-dir "$W2" --week3-dir "$W3"
python3 -BS -m tools.eiel assist d4 evidence
```

## 5. Live ERG & Engine Defect Status

- **Read-only live ERG check** (`https://pmcontrolworkbench.com/emergence/api/v1/{research/resume,capabilities,pipeline}`, HTTP 200; no secrets read into output or printed): `enabled: true`, `worker_fresh: true`, `pause_reason: "review_requested"`, `revision: 236`, `source_revision: "e1caaa8c8b3818e20ad9cb32cb107c5140695794"`, `grants: []`, `native_grants: []`, `holds: []`, `active_job_id: null`, `active_cpu_item_id: null`, `items: []`. Local `erg-grant list` confirmed `0` active grants (`automatic: []`).
- **Engine defects:** R1–R10 affect W32 CUDA / Workhorse / ordinary Python reducers and selection, NOT standalone D2 four-row `sim.cpp`, eight-row `original0.cpp`, `sixrow_engine.hpp` (`native_energy`), or D4 CPU drivers.
