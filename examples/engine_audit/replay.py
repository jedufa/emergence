"""Reproduce the historical synthetic cases in a fresh, CPU-only public source export."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

from check_critical import REVISIONS

HERE = Path(__file__).resolve().parent
REVISION = REVISIONS["before"][0]
CASES = (
    Path("A01/repro_cpu_gridworld_runner.py"),
    Path("A01/repro_patch_memory_family.py"),
    Path("A01/repro_wdl_dropout.py"),
    Path("A02/repro_python_bugs.py"),
    Path("A04/repro_06_cpu_native_wdl_metrics_drop.py"),
    Path("A05/repro_science_compiler_continuation_seeds.py"),
    Path("A06/repro_diploid_memory_dim_crash.py"),
    Path("A06/repro_genome_upgrade_v2_memory_ladder.py"),
    Path("A07/repro_fixed_mlp_and_nan.py"),
    Path("A07/repro_python_policy_perception.py"),
    Path("A08/repro_cpu_ecology_conservation.py"),
    Path("A09/repro_a09_001_birth_provenance.py"),
    Path("A09/repro_a09_005_bank_state_swallow.py"),
    Path("A11/adv_09_science_controls.py"),
    Path("claims/v01_claim1_workhorse_mutation_prng.py"),
    Path("claims/v01_claim2_trait_digest.py"),
    Path("claims/v01_claim3_science_controls_scratch.py"),
    Path("claims/v01_claim4_seeds_and_wdl_dropout.py"),
    Path("claims/v02_claim5_repro.py"),
    Path("claims/v02_claim6_repro.py"),
    Path("claims/v02_claim7_python_repro.py"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    groups = sorted({case.parent.name for case in CASES})
    parser.add_argument("group", choices=["all", *groups])
    args = parser.parse_args()
    if sys.version_info < (3, 12):
        parser.error("Use Python 3.12 or newer for safe tar extraction.")
    cases = [case for case in CASES if args.group in ("all", case.parent.name)]
    if not all((HERE / case).is_file() for case in cases):
        parser.error("Missing probe. Use a complete checkout.")
    with tempfile.TemporaryDirectory(prefix="engine-audit-") as tmp:
        root = Path(tmp).resolve()
        archive = root / "source.tar"
        subprocess.run(["git", "--no-replace-objects", "archive", "-o", str(archive), REVISION],
                       cwd=HERE.parents[1], check=True)
        project = root / "source"
        with tarfile.open(archive) as tar:
            tar.extractall(project, filter="data")
        env = dict(os.environ, PYTHONPATH=str(project), TMPDIR=tmp, CUDA_VISIBLE_DEVICES="",
                   EIEL_RUNTIME_ROOT=str(root / "runtime"), EIEL_ARTIFACT_ROOT=str(root / "artifacts"),
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   NUMBA_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        for name in cases:
            print(f"\n=== {name} @ {REVISION} ===", flush=True)
            dest = project / "examples/engine_audit" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as stream:
                stream.write((HERE / name).read_bytes())
            subprocess.run([sys.executable, "-B", str(dest)], cwd=project, env=env, check=True)
        print(f"Completed {len(cases)} probes. Interpret observations against the historical source.")


if __name__ == "__main__":
    main()
