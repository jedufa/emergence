"""Reproducible CPU and optional CUDA build. No campaign, device access or Torch."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
NATIVE = ROOT / "engine/perf/cuda_full_evolution_v2/native"


def source_id():
    digest = sha256()
    for path in [NATIVE / "full_evolution_v2.cu", NATIVE / "serial_host_v1.hpp",
                 *(HERE / name for name in ("genes.hpp", "protocol.hpp", "overlay.hpp",
                                            "dispatch.hpp", "runner.cu", "reference.cpp",
                                            "build.py", "backend.py", "campaign.py", "archive.json"))]:
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def compiler():
    choices = [shutil.which("nvcc")] + [Path(base) / "bin/nvcc" for base in
                                       (os.getenv("CUDA_HOME"), os.getenv("CUDA_PATH"),
                                        "/usr/local/cuda") if base]
    for path in choices:
        if path and Path(path).is_file():
            return Path(path).resolve()
    raise RuntimeError("nvcc missing. Put CUDA's bin on PATH or set CUDA_HOME")


def build(work, arch=None):
    if arch and not re.fullmatch(r"sm_[0-9]{2,3}", arch):
        raise ValueError("specify an architecture such as sm_89")
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    cxx = os.environ.get("CXX", "g++")
    gpu, cpu, obj = work / "duet-gpu", work / "duet-cpu", work / "host.o"
    before = source_id()
    with (work / "compile.log").open("w") as log:
        def run(*args):
            print(*args, file=log, flush=True)
            result = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, timeout=600)
            if result.returncode:
                raise RuntimeError("compile failed\n" + (work / "compile.log").read_text(
                    errors="replace")[-3000:])

        flags = [cxx, "-std=c++20", "-O3", "-fno-strict-aliasing"]
        run(cxx, "--version")
        if not arch:
            run(*flags, "-DDUET_REFERENCE", HERE / "reference.cpp", "-o", cpu)
        if arch:
            nvcc = compiler()
            run(nvcc, "--version")
            run(*flags, "-c", HERE / "reference.cpp", "-o", obj)
            # Ordinary toolkit installs and self-contained compiler wheels.
            lib = nvcc.parents[1] / "lib"
            extra = ["-L" + str(lib)] if (lib / "libcudart_static.a").exists() else []
            run(nvcc, "-ccbin", cxx, "-std=c++17", "-O3", "-arch=" + arch, "--extended-lambda", "--expt-relaxed-constexpr",
                "-Xcompiler=-fno-strict-aliasing", "-Xptxas=-v", HERE / "runner.cu", obj,
                *extra, "-o", gpu)
    if before != source_id():
        raise RuntimeError("source changed during build")
    return (gpu, None) if arch else (None, cpu)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-only", metavar="sm_NN", help="compile CUDA for this architecture")
    parser.add_argument("--out", type=Path, help="empty directory to retain binaries and build log")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        if args.out:
            args.out.mkdir(exist_ok=True, parents=True)
            if any(args.out.iterdir()):
                parser.error("--out must be empty")
        build(args.out or Path(work), args.build_only)
        print("Compiled", args.build_only or "CPU only", source_id(), "without running a GPU.")
