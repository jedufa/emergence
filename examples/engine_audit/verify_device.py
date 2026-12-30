"""Build the repaired kernels in a fresh directory, then run strict CUDA checks.

Use a development checkout on an idle, authorized workstation. No service is
contacted and no installed artifact is replaced. Run as
python -m examples.engine_audit.verify_device OUTPUT_DIRECTORY
or use --preflight to check the local prerequisites without building.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

from .secondary_device_cases import SECONDARY

ROOT = Path(__file__).resolve().parents[2]
W32 = (
    "tests/test_eiel_w32_transition_rev2.py::test_science_transition_on_device",
    "tests/test_eiel_cuda_full_evolution_v2_gpu.py::test_eager_and_single_node_graph_are_byte_event_counter_exact",
    "tests/test_eiel_cuda_full_evolution_v2_gpu.py::test_temporal_k_decomposition_is_exact",
    "tests/test_eiel_cuda_full_evolution_v2_gpu.py::test_world_uid_partition_and_reorder_invariance",
    "tests/test_eiel_cuda_full_evolution_v2_gpu.py::test_checkpoint_restore_rejects_frontier_tampering",
    "tests/test_eiel_cuda_full_evolution_v2_gpu.py::test_reference_and_optimized_are_integer_state_exact",
    "tests/test_eiel_cuda_full_evolution_v2_direct_sparse_gpu.py::test_direct_sparse_overflow_rolls_back_grows_and_retries_exactly",
    "tests/test_eiel_cuda_full_evolution_v2_direct_sparse_gpu.py::test_direct_sparse_checkpoint_restore_continuation_is_exact",
    "tests/test_eiel_cuda_full_evolution_v2_direct_sparse_gpu.py::test_native_direct_sparse_rejects_unsafe_aliases_before_launch",
    "tests/test_eiel_cuda_v2_compact_science_capture_gpu.py",
)
WORKHORSE = (
    "tests/test_eiel_workhorse_control_restore.py::test_controlled_rollback_and_split_on_device",
    "tests/test_eiel_workhorse_independent_oracle.py::test_one_world_native_matches_independent_model",
    "tests/test_eiel_workhorse_independent_oracle.py::test_native_ordinary_mutations_reach_all_loci_and_match_gate",
)
ADDITIONAL = (
    "tests/perf/test_eiel_cuda_architecture_b_generation.py::test_generation_jitter_is_local_to_a_generation",
    "tests/perf/test_eiel_stable_gru_cpu_production_parity_v1.py::test_stable_gru_gpu_adjacent_logits_and_storage_ownership",
    "tests/perf/test_eiel_island_density.py::test_island_observations_divide_counts_exactly_once[cuda]",
    "tests/perf/test_eiel_cuda_architecture_b_counted_active.py::test_invalid_active_row_is_rejected_without_world_writes",
    "tests/perf/test_eiel_cuda_architecture_b_counted_active.py::test_dead_scripted_owner_releases_occupancy",
    "tests/perf/test_eiel_cuda_architecture_b_counted_active.py::test_counted_fixed_mlp_matches_compact_exact_pcg_and_zero_count",
)
BACKENDS = ("reference_phased_v2", "phase_graph_v2", "fused_cta_temporal_v2")
SHAPE = "w64h64p1024c2048"
# Keep the expansion explicit. A selector alone can still match after a
# parameter value or a test within a selected module has disappeared.
EXPECTED_COUNTS = {W32: 19, WORKHORSE: 5, ADDITIONAL: 10, SECONDARY: 33}


def _identity():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    if git("status", "--porcelain"):
        raise ValueError("use a clean checkout to bind the reviewed revision")
    return git("rev-parse", "HEAD")


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _controller_objects(output: Path, capability: tuple[int, int]) -> dict[str, str]:
    """Compile the three independent, Torch-free controller translation units."""
    architecture = "sm_%d%d" % capability
    objects = {}
    for stem in ("persistent_generation_kernel", "phased_controller_v1_kernels",
                 "stackless_birth_generation_kernel"):
        name = "cuda_architecture_b_" + stem
        source = ROOT / "engine" / "perf" / (name + ".cu")
        artifact = output / (name + ".o")
        command = [
            "nvcc", "-std=c++17", "--expt-relaxed-constexpr", "-arch=" + architecture,
            "-Xcompiler=-fPIC", "-Xptxas=-O0", "-c", str(source), "-o", str(artifact),
        ]
        with (output / (name + ".log")).open("xb") as log:
            subprocess.run(command, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)
        if artifact.stat().st_size == 0:
            raise RuntimeError(f"No object code emitted for {name}")
        objects[name] = _hash(artifact)
    return objects


def _passing_cases(path: Path, nodes) -> int:
    cases = ET.parse(path).findall(".//testcase")
    if not cases or any(
        c.find(tag) is not None for c in cases for tag in ("error", "failure", "skipped")
    ):
        raise ValueError(f"{path.name} has an absent, failed or skipped device comparison")
    expected = EXPECTED_COUNTS.get(tuple(nodes))
    identities = {(c.get("classname"), c.get("name")) for c in cases}
    if len(identities) != len(cases) or (expected is not None and len(cases) != expected):
        raise ValueError(f"{path.name} has a duplicate or incomplete parameter set")
    for node in nodes:
        module, _, name = node.partition("::")
        if not any(
            c.get("classname", "").split(".")[-1] == Path(module).stem
            and (not name or name == c.get("name") or c.get("name", "").startswith(name + "["))
            for c in cases
        ):
            raise ValueError(f"{path.name} has no result for {node}")
    return len(cases)


def _sanitizer_summary(path: Path, tool: str) -> None:
    # A wrapper exit code alone does not establish that device checks ran.
    # Racecheck also reports hazards below the error threshold.
    kind, expected = {
        "memcheck": ("ERROR SUMMARY:", "0 errors"),
        "racecheck": ("RACECHECK SUMMARY:", "0 hazards displayed (0 errors, 0 warnings)"),
    }[tool]
    seen = False
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            line = re.sub(r"^=+\s*", "", line.strip())
            if line.startswith(kind):
                if line[len(kind):].strip() != expected:
                    raise ValueError(f"{path.name} has a nonzero or unknown sanitizer result")
                seen = True
    if not seen:
        raise ValueError(f"{path.name} lacks a {tool} summary")


def _check(output, route, nodes, binary_env, tool):
    label = route + "-" + tool
    report = output / (label + ".xml")
    command = [sys.executable, "-m", "pytest", "-q", "-o", "addopts=",
               "--junitxml", str(report), *nodes]
    if tool != "plain":
        command = ["compute-sanitizer", "--tool", tool, "--error-exitcode", "86",
                   "--target-processes", "all", *command]
    env = dict(os.environ, **binary_env)
    env.pop("PYTEST_ADDOPTS", None)
    logfile = output / (label + ".log")
    with logfile.open("xb") as log:
        proc = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"{label} exited with {proc.returncode}")
    if tool != "plain":
        _sanitizer_summary(logfile, tool)
    return {"passed": _passing_cases(report, nodes), "xml_sha256": _hash(report),
            "log_sha256": _hash(logfile)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not args.preflight and not args.output:
        parser.error("supply a new private output directory outside the checkout")
    import torch

    available = torch.cuda.is_available()
    checks = {name: shutil.which(name) is not None
              for name in ("nvcc", "compute-sanitizer", "c++", "ninja")}
    checks["cuda_device"] = available
    checks["cuda_pytorch"] = bool(torch.version.cuda)
    print(json.dumps(checks, sort_keys=True), flush=True)
    if not all(checks.values()):
        return 2
    if args.preflight:
        return 0
    output = args.output.resolve()
    if output.is_relative_to(ROOT) or output.exists():
        parser.error("output must be new and outside the checkout")
    commit = _identity()
    output.mkdir(mode=0o700, parents=True)
    from engine.perf.cuda_full_evolution_v2.build import build_prebuilt_cuda_full_evolution_v2
    from engine.perf.cuda_full_evolution_v2.workhorse.build import build_workhorse_prebuilt_v2

    record = {
        "commit": commit, "device": torch.cuda.get_device_name(), "pytorch": torch.__version__,
        "cuda": torch.version.cuda, "workhorse_shape": SHAPE, "results": {},
        "failures": [], "artifacts": {}, "qualified": False,
    }
    try:
        record["controller_objects"] = _controller_objects(output, torch.cuda.get_device_capability())
    except Exception as error:
        record["failures"].append("controller-build")
        print(f"Standalone controller build failed. {error}", file=sys.stderr, flush=True)
    routes = ("w32", *BACKENDS, "additional", "secondary")
    for route in routes:
        if _identity() != commit:
            raise RuntimeError("source changed during verification")
        try:
            if route == "w32":
                artifact = build_prebuilt_cuda_full_evolution_v2(output / route)
                env = {"EIEL_FULL_EVOLUTION_CUDA_V2_PREBUILT": str(artifact)}
                nodes = W32
            elif route in BACKENDS:
                artifact = build_workhorse_prebuilt_v2(output / route, shape_id=SHAPE, backend_id=route)
                env = {"EIEL_FULL_EVOLUTION_WORKHORSE_V2_PREBUILT": str(artifact)}
                nodes = WORKHORSE
            elif route == "secondary":
                artifact, nodes = None, SECONDARY
                env = {
                    "EIEL_C2_POLICY_PARALLEL_R12_PROBE": "1",
                    "EIEL_C4_R13_TRANSPORT_PROBE": "1",
                    "EIEL_TWRNGV2_GPU": "1",
                    "EIEL_HAPB_V2_EXPERIMENTAL": "1",
                    "EIEL_TWRNGV2_CUDA_BUILD_ROOT": str(output / "tw"),
                    "EIEL_OPTION_D_CUDA_BUILD_ROOT": str(output / "option_d"),
                    "EIEL_HAPB_RNGV2_CUDA_BUILD_ROOT": str(output / "hapb"),
                }
            else:
                artifact, env, nodes = None, {}, ADDITIONAL
            if artifact is not None:
                record["artifacts"][route] = _hash(artifact)
        except Exception as error:
            record["failures"].append(route + "-build")
            print(f"{route} build failed. {error}", file=sys.stderr, flush=True)
            continue
        for tool in ("plain", "memcheck", "racecheck"):
            label = route + "-" + tool
            print(label, flush=True)
            try:
                record["results"][label] = _check(output, route, nodes, env, tool)
            except Exception as error:
                record["failures"].append(label)
                print(error, file=sys.stderr, flush=True)
    if _identity() != commit:
        raise RuntimeError("source changed during verification")
    record["passed"] = not record["failures"] and len(record["results"]) == 3 * len(routes)
    with (output / "verification.json").open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, sort_keys=True)
    return 0 if record["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
