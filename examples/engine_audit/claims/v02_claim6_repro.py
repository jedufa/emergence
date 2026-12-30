"""V02 reproduction for Claim 6 (isolated temporary directory).

Constructs a campaign atlas JSON matching aggregate_science_campaign_atlas_v1's
exact schema (emergence_evidence/science_campaign_atlas_v1.py:581-611), runs
run_science_with_report_v1, and checks whether any arm-level measurement survives
in the retained Markdown report after owner cleanup deletes the raw JSON files.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from eiel_composition import science_run_report as reporting
from engine.campaigns import root_retirement


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="v02_claim6_") as td:
        tmp = Path(td)
        runtime_base = tmp / "causyl-runtime"
        runtime_base.mkdir()
        owner_parent = runtime_base / "owned"
        report_parent = tmp / "reports"
        pending_root = runtime_base / "pending"

        orig_roots = root_retirement.CANONICAL_RUNTIME_ROOTS
        orig_assert = root_retirement._assert_live_state_clear
        orig_src = reporting._source_context
        root_retirement.CANONICAL_RUNTIME_ROOTS = frozenset({runtime_base})
        root_retirement._assert_live_state_clear = lambda root: None
        reporting._source_context = lambda repo: {
            "commit": "9" * 40,
            "source_patch": "",
            "additional_source_files": {},
        }
        try:
            req_path = tmp / "request.json"
            req_path.write_text(
                json.dumps(
                    {
                        "campaign_id": "v02-claim6-repro",
                        "question": "Does arm A differ from arm B?",
                        "run": {"total_ticks": 100},
                    }
                )
            )
            atlas_payload = {
                "schema_version": "eiel_science_campaign_atlas_result_v1",
                "request_sha256": {"algorithm": "sha256", "hex": "a" * 64},
                "bundle_content_sha256": {"algorithm": "sha256", "hex": "b" * 64},
                "reducer_id": "compact_world_atlas_v1",
                "reducer_contract_version": "1",
                "reducer_descriptor_sha256": {"algorithm": "sha256", "hex": "c" * 64},
                "output_contract_id": "compact_world_atlas_output_v1",
                "logical_world_count": 2,
                "physical_batch_count": 1,
                "physical_composition_used": False,
                "source_batch_result_sha256s": [{"algorithm": "sha256", "hex": "d" * 64}],
                "world_results": [
                    {
                        "world_id": "arm-A-w0",
                        "arm": "arm_A",
                        "birth_count": 42,
                        "death_count": 17,
                        "maximum_lineage_depth": 9,
                        "completed_lifetime_metric_totals": {"alive_ticks": 1234},
                    },
                    {
                        "world_id": "arm-B-w0",
                        "arm": "arm_B",
                        "birth_count": 5,
                        "death_count": 30,
                        "maximum_lineage_depth": 2,
                        "completed_lifetime_metric_totals": {"alive_ticks": 210},
                    },
                ],
                "strategy_attribution_result": {
                    "schema_version": "eiel_science_strategy_attribution_result_v1",
                    "logical_world_count": 2,
                    "physical_batch_count": 1,
                    "world_results": [
                        {"world_id": "arm-A-w0", "causal_classification": {"class": "A"}},
                        {"world_id": "arm-B-w0", "causal_classification": {"class": "D"}},
                    ],
                    "classification_counts": {
                        "A": 1,
                        "B": 0,
                        "C": 0,
                        "D": 1,
                        "E": 0,
                        "UNRESOLVED": 0,
                    },
                },
                "result_sha256": {"algorithm": "sha256", "hex": "e" * 64},
            }

            def executor(request, **options):
                run = options["runtime_parent"] / "run"
                mat = options["materialization_parent"] / "plan"
                run.mkdir(parents=True)
                mat.mkdir(parents=True)
                agg_path = run / "campaign_atlas_result.json"
                agg_path.write_text(json.dumps(atlas_payload))
                (run / "batch_0_raw.json").write_text('{"raw": 1}')
                resolved = {}
                for key in ("base_campaign_plan", "science_context"):
                    p = mat / f"{key}.json"
                    p.write_text(json.dumps({"identity": key}))
                    resolved[key] = {
                        "path": str(p),
                        "file_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                    }
                (mat / "science_request_plan_receipt.json").write_text(
                    json.dumps({"resolved_inputs": resolved})
                )
                return {
                    "ok": True,
                    "status": "COMPLETED",
                    "runtime_root": str(run),
                    "materialization_root": str(mat),
                    "lifecycle_closeout": {
                        "inventory_complete": True,
                        "terminal_status": "completed",
                    },
                    "aggregate": {
                        "result": {
                            "path": str(agg_path),
                            "file_sha256": hashlib.sha256(agg_path.read_bytes()).hexdigest(),
                        }
                    },
                }

            res = reporting.run_science_with_report_v1(
                req_path,
                executor=executor,
                repo_root=tmp,
                owner_parent=owner_parent,
                report_parent=report_parent,
                pending_root=pending_root,
            )
            report_text = Path(res["report_path"]).read_text()
            print("run_status:", res["status"])
            print("owner_dir_children_after_cleanup:", list(owner_parent.iterdir()))
            for needle in ("arm_A", "arm_B", "birth_count", "death_count", "maximum_lineage_depth", "1234", "210", "world_results", "classification_counts"):
                print(f"retained_report_contains({needle!r}):", needle in report_text)
        finally:
            root_retirement.CANONICAL_RUNTIME_ROOTS = orig_roots
            root_retirement._assert_live_state_clear = orig_assert
            reporting._source_context = orig_src


if __name__ == "__main__":
    main()
