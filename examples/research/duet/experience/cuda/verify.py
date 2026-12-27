"""Reproduce the CPU and cooperative kernel checks. Never launches a GPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__:
    from . import backend, build
else:
    import backend
    import build

HERE = Path(__file__).resolve().parent


def run(*args, **kwargs):
    return subprocess.run(args, cwd=HERE, check=True, timeout=1800, **kwargs)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--jobs", type=int, default=min(9, os.cpu_count() or 1))
    cli.add_argument("--integration", action="store_true", help="also simulate a detached restart")
    args = cli.parse_args()
    if args.jobs < 1:
        cli.error("--jobs must be positive")
    source = build.source_id()
    with tempfile.TemporaryDirectory() as work:
        root = Path(work).resolve()
        py = [sys.executable, "-BS"]
        cxx = [os.getenv("CXX", "g++"), "-std=c++20", "-O3", "-fno-strict-aliasing"]
        run(*py, "test_backend.py")
        run(*py, "test_campaign.py")
        run(*cxx, "-DDUET_UNITS=2", "genes_test.cpp", "-o", root / "genes")
        run(root / "genes")
        _, oracle = build.build(root)
        # Compare recorded SHA-256 frames before relying on the oracle. Binary
        # hashes can legitimately differ across compilers and build locations.
        actual = root / "archive.json"
        run(*py, "archive_test.py", "--exe", oracle, "--out", actual, "--jobs", str(args.jobs))
        expected = json.loads((HERE / "archive.json").read_bytes())
        observed = json.loads(actual.read_bytes())
        if observed["results"] != expected["results"] or observed["total"] != 18:
            raise RuntimeError("archive outcomes differ from frozen controls")
        for record in observed["results"]:
            case = " ".join(map(str, record["case"]))
            payload = backend.HEADER + record["row"].replace(" ", ",").encode("ascii") + b"\n"
            backend.validate([case], payload)
        run(*cxx, "-DDUET_REFERENCE", "-DDUET_LANES", "host_lanes.cpp", "reference.cpp",
            "-o", root / "lanes")

        def compare(index):
            row = run(root / "lanes", str(index), stdout=subprocess.PIPE).stdout
            case = b" ".join(row.split()[:7]) + b"\n"
            backend.validate([case.decode("ascii").strip()], backend.HEADER + row.replace(b" ", b","))
            direct = run(oracle, input=case, stdout=subprocess.PIPE).stdout
            if row != direct:
                raise RuntimeError(f"serial replay disagreement for test {index}")
            return row

        with ThreadPoolExecutor(args.jobs) as pool:
            rows = b"".join(pool.map(compare, range(9)))
        print("9 cooperative host comparisons passed. Ordered row SHA-256", sha256(rows).hexdigest(),
              flush=True)
        if args.integration:
            run(*py, "integration_test.py")
        if source != build.source_id():
            raise RuntimeError("launch sources changed during checks")
        print("Host checks passed for", source, "Device validation remains open.")


if __name__ == "__main__":
    main()
