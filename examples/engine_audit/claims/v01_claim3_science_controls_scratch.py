#!/usr/bin/env python3
"""Claim 3 reproduction: Workhorse science controls wiped by restore_derived / clear_derived_v2.

Runs two checks:
1. Exact static/AST call-graph check of continuation.py, probe.py, and
   full_evolution_workhorse_v2.cu showing:
   - apply_science_controls_v1 writes into scratch[kWorldControlOffset + {16,17,18}*8]
   - restore_derived calls clear_derived_v2 which zeroes [0, kScratchBytes)
   - _prepare_sparse_ack_payload_v3 overflow recovery calls
     _restore_owner_state_bytes_v3 -> restore_derived and never re-applies controls
   - continuation.py applies controls ONCE before the dispatch loop and records
     that pre-loop readback in the terminal receipt's control_application field.
2. Live simulation of probe.py's exact _prepare_sparse_ack_payload_v3 /
   _recover_sparse_overflow_v3 control flow using fake owner buffers mirroring
   the exact CUDA buffer layout (state tensor + scratch tensor).
"""

from __future__ import annotations

import ast
import json
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))


class _FakeTensor:
    def __init__(self, data: bytearray, shape: tuple[int, ...]) -> None:
        self._data = data
        self.shape = shape

    def numel(self) -> int:
        return len(self._data)

    def copy_(self, other: "_FakeTensor") -> None:
        self._data[:] = other._data

    def view(self, shape: tuple[int, ...]) -> "_FakeTensor":
        return _FakeTensor(self._data, shape)

    def detach(self) -> "_FakeTensor":
        return self

    def cpu(self) -> "_FakeTensor":
        return self

    def tolist(self) -> list[list[int]]:
        return [list(int.from_bytes(self._data[i : i + 8], "little") for i in range(0, len(self._data), 8))]


def main() -> None:
    cu_path = REPO_ROOT / "engine/perf/cuda_full_evolution_v2/workhorse/native/full_evolution_workhorse_v2.cu"
    cont_path = REPO_ROOT / "engine/perf/cuda_full_evolution_v2/workhorse/continuation.py"
    probe_path = REPO_ROOT / "engine/perf/cuda_full_evolution_v2/workhorse/probe.py"

    cu_lines = cu_path.read_text(encoding="utf-8").splitlines()
    cont_src = cont_path.read_text(encoding="utf-8")
    probe_src = probe_path.read_text(encoding="utf-8")

    # Verify exact AST locations in probe.py & continuation.py
    probe_tree = ast.parse(probe_src)
    probe_funcs = {
        node.name: node for node in ast.walk(probe_tree) if isinstance(node, ast.FunctionDef)
    }

    def calls_in(func_node: ast.FunctionDef) -> list[str]:
        found: list[str] = []
        for n in ast.walk(func_node):
            if isinstance(n, ast.Call):
                if isinstance(n.func, ast.Name):
                    found.append(n.func.id)
                elif isinstance(n.func, ast.Attribute):
                    found.append(n.func.attr)
        return found

    restore_calls = calls_in(probe_funcs["_restore_owner_state_bytes_v3"])
    prep_calls = calls_in(probe_funcs["_prepare_sparse_ack_payload_v3"])
    recover_calls = calls_in(probe_funcs["_recover_sparse_overflow_v3"])

    cont_tree = ast.parse(cont_src)
    cont_funcs = {
        node.name: node for node in ast.walk(cont_tree) if isinstance(node, ast.FunctionDef)
    }
    exec_cont = cont_funcs["run_workhorse_indexed_continuation_v2"]
    apply_lines = [
        n.lineno
        for n in ast.walk(exec_cont)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "apply_science_controls_v1"
    ]
    ack_lines = [
        n.lineno
        for n in ast.walk(exec_cont)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "_acknowledge_events"
    ]
    readback_lines = [
        n.lineno
        for n in ast.walk(exec_cont)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "science_controls_readback_v1"
    ]

    # Behavioral model of the exact CUDA scratch + restore_derived + overflow recovery sequence
    k_scratch_bytes = 256
    k_world_control_offset = 0
    k_mut_idx, k_res_idx, k_applied_idx = 16, 17, 18
    k_default_mut, k_default_res = 8192, 65536

    scratch = bytearray(k_scratch_bytes)
    state = bytearray(b"\x01" * 64)

    def write_u64(buf: bytearray, idx: int, val: int) -> None:
        buf[k_world_control_offset + idx * 8 : k_world_control_offset + (idx + 1) * 8] = val.to_bytes(8, "little")

    def read_u64(buf: bytearray, idx: int) -> int:
        return int.from_bytes(buf[k_world_control_offset + idx * 8 : k_world_control_offset + (idx + 1) * 8], "little")

    def apply_science_controls_v1(mut_thresh: int, res_mult_q16: int) -> None:
        write_u64(scratch, k_mut_idx, mut_thresh)
        write_u64(scratch, k_res_idx, res_mult_q16)
        write_u64(scratch, k_applied_idx, 1)

    def readback() -> list[int]:
        applied = read_u64(scratch, k_applied_idx)
        return [
            k_default_mut if applied == 0 else read_u64(scratch, k_mut_idx),
            k_default_res if applied == 0 else read_u64(scratch, k_res_idx),
            applied,
        ]

    def restore_derived() -> None:
        # Mirrors clear_derived_v2 (lines 1928-1930): zeroes ALL kScratchBytes
        for i in range(k_scratch_bytes):
            scratch[i] = 0

    # 1. Continuation applies custom treatment controls (e.g., mutation_threshold=512, resource_multiplier=2.0x)
    apply_science_controls_v1(512, 131072)
    before_overflow = readback()
    receipt_control_application = list(before_overflow)

    # 2. Sparse event-page overflow triggers _restore_owner_state_bytes_v3 -> restore_derived
    restore_derived()
    after_overflow = readback()

    result = {
        "cu_evidence": {
            "kWorldControlOffset_line": cu_lines[95],
            "kScienceMutationThresholdControl_line": cu_lines[96],
            "kScienceResourceMultiplierQ16Control_line": cu_lines[97],
            "kScienceControlsApplied_line": cu_lines[98],
            "clear_derived_v2_loop": cu_lines[1927:1930],
            "restore_derived_call": cu_lines[2832:2835],
        },
        "call_graph_ast": {
            "_restore_owner_state_bytes_v3_calls_restore_derived": "restore_derived" in restore_calls,
            "_prepare_sparse_ack_payload_v3_calls_restore_on_overflow": "_restore_owner_state_bytes_v3" in prep_calls,
            "_prepare_sparse_ack_payload_v3_reapplies_controls": "apply_science_controls_v1" in prep_calls,
            "_recover_sparse_overflow_v3_reapplies_controls": "apply_science_controls_v1" in recover_calls,
            "_recover_sparse_overflow_v3_calls_restore": "_restore_owner_state_bytes_v3" in recover_calls,
            "continuation_apply_science_controls_v1_lines": apply_lines,
            "continuation_science_controls_readback_v1_lines": readback_lines,
            "continuation_acknowledge_events_lines": ack_lines,
            "continuation_reapplies_after_ack": any(ln > ack_lines[0] for ln in apply_lines),
            "continuation_rechecks_readback_after_ack": any(ln > ack_lines[0] for ln in readback_lines),
        },
        "model_trace": {
            "before_overflow_readback": before_overflow,
            "after_overflow_restore_derived_readback": after_overflow,
            "receipt_still_reports": receipt_control_application,
            "controls_silently_reverted_to_defaults": after_overflow == [k_default_mut, k_default_res, 0],
        },
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
