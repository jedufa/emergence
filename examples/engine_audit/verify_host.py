"""Build and run standalone host probes with AddressSanitizer and UBSan.

Use a development checkout with a C++ compiler and the CUDA headers for
the host-side settlement and mating probes. Logs go to stderr and a
machine-readable summary goes to stdout. Host probes do not exercise a GPU.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
PERF = Path("engine/perf")
REC = PERF / "native/recurrent"
WDL = Path("engine/native_runtime/wdl")
PROBES = {
    "modular": ("tests/perf/modular_recurrent_cpu_oracle_probe_v1.cpp",
                REC / "modular_recurrent_cpu_oracle_c_api_v1.cpp"),
    "stable": ("tests/perf/stable_gru_cpu_oracle_probe_v1.cpp",
               REC / "stable_gru_cpu_oracle_c_api_v1.cpp", REC / "stable_gru_v1.cpp"),
    "activation": ("tests/perf/recurrent_activation_reference.cpp",),
    "wdl": ("tests/evolvability/wdl/wdl_cpu_oracle_probe.cpp",
            WDL / "wdl_native_contract.cpp", WDL / "wdl_cpu_oracle.cpp",
            WDL / "wdl_cpu_oracle_c_api.cpp"),
    "wdl_contract": ("tests/evolvability/wdl/wdl_native_contract_probe.cpp",
                     WDL / "wdl_native_contract.cpp"),
    "w32": ("tests/w32_transition_rev2.cpp",),
    "w32_oracle": ("tests/w32_observer_rev2.cpp",),
    "historical": ("tests/w32_reference_fixture.cpp",),
    "q10": ("tests/perf/genome_upgrade_v2_host_sanitizer_probe.cpp",),
    "settlement": ("tests/perf/test_eiel_cuda_architecture_b_compact_summary_host_settlement_v1.cpp",
                   PERF / "cuda_architecture_b_compact_summary_host_settlement_v1.cpp"),
    **{name: (f"tests/perf/test_cuda_architecture_b_{name}.cpp",) for name in (
        "flattened_birth_scratch_v2", "flattened_mate_birth_scalar_genome_v3",
        "generation_reset", "jungle_primitives", "persistent_mate_birth_neutral_selection_v1",
        "persistent_mate_birth_plan_v1",
    )},
}


def _execute(name, executable, work, env):
    # These two binaries consume tables on stdin. Reuse the independent
    # Python models to generate them and verify every reported transition.
    drivers = {
        "w32_oracle": ("tests/test_eiel_w32_economy_oracle.py",
                       "test_independent_w32_trajectories", range(6)),
        "flattened_mate_birth_scalar_genome_v3": (
            "tests/perf/test_eiel_cuda_architecture_b_flattened_mate_birth_scalar_genome_v3.py",
            "test_cpu_executable_matches_cpython_recombination_and_rng_order", (0, 1, 2, 3, 64)),
    }
    if name not in drivers:
        return subprocess.run([executable], cwd=work, stdout=subprocess.DEVNULL, env=env)
    path, function, cases = drivers[name]
    script = (
        "import runpy,sys,pathlib\n"
        "check=runpy.run_path(sys.argv[1])[sys.argv[2]]\n"
        "for case in sys.argv[4:]: check(pathlib.Path(sys.argv[3]),int(case))\n"
    )
    return subprocess.run([sys.executable, "-E", "-c", script, path, function,
                           executable, *map(str, cases)], cwd=ROOT, env=env, stdout=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default="g++")
    parser.add_argument("--cuda-include", type=Path, help="directory containing cuda_runtime.h")
    parser.add_argument("--without-leak-check", action="store_true",
                        help="Use only when tracing prevents LeakSanitizer from running")
    parser.add_argument("--probe", action="append", choices=sorted(PROBES))
    args = parser.parse_args()
    checks = {}
    flags = ["-std=c++20", "-O1", "-fno-omit-frame-pointer", "-fno-strict-aliasing",
             "-ffp-contract=off", "-fno-fast-math", "-fsanitize=address,undefined,float-cast-overflow",
             "-fno-sanitize-recover=all", "-I.", f"-I{PERF}", f"-I{REC}"]
    if args.cuda_include:
        flags += ["-I", str(args.cuda_include.resolve())]
    env = dict(os.environ, UBSAN_OPTIONS="halt_on_error=1:print_stacktrace=1",
               ASAN_OPTIONS=f"halt_on_error=1:detect_leaks={int(not args.without_leak_check)}")
    with tempfile.TemporaryDirectory(prefix="engine-check-") as work:
        for name in args.probe or PROBES:
            print(f"Checking {name}", file=sys.stderr, flush=True)
            out = Path(work) / name
            build = subprocess.run([args.compiler, *flags, *PROBES[name], "-o", out],
                                   cwd=ROOT, stdout=sys.stderr, env=env)
            if build.returncode:
                checks[name] = {"build_status": build.returncode}
                continue
            run = _execute(name, out, work, env)
            checks[name] = {"exit_status": run.returncode, "sha256": sha256(out.read_bytes()).hexdigest()}
    passed = all(check.get("exit_status") == 0 for check in checks.values()) and bool(checks)
    print(json.dumps({"passed": passed, "leak_check": not args.without_leak_check,
                      "compiler_flags": [f for f in flags if f.startswith("-f")], "probes": checks}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
