"""Development only. Run on a separate Linux analysis host, never on the campaign PC."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import subprocess
from variants import VARIANTS

HERE = Path(__file__).resolve().parent
CUDA = HERE.parent
CXX = os.environ.get("CXX", "g++")
FLAGS = [CXX, "-std=c++20", "-O3", "-fno-strict-aliasing"]
LANES = ["-DDUET_REFERENCE", "-DDUET_LANES"]


def run(cmd):
    return subprocess.check_output(cmd, cwd=HERE, timeout=600)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True)
    checks = json.loads((CUDA / "checks.json").read_bytes())["cooperative_host"]
    expected = ("\n".join(checks["rows"])+"\n").encode()
    if sha256(expected).hexdigest() != checks["output_sha256"]:
        raise ValueError("invalid saved replay rows")
    ref = root / "reference.o"
    run([*FLAGS, *LANES, "-c", CUDA / "reference.cpp", "-o", ref])

    def replay(name):
        out = root / name
        run([*FLAGS, *LANES, *VARIANTS[name], "replay.cpp", ref, "-o", out])
        rows = b"".join(run([out, str(i)]) for i in range(9))
        (root / (name+".txt")).write_bytes(rows)
        if rows != expected:
            raise RuntimeError(f"replay mismatch in {name}")
        print(name, "9/9 exact", flush=True)
        return name, sha256(rows).hexdigest()

    def unit(name):
        out = root / (name+"-unit")
        extra = {"board_frame":["-DFINAL_FRAME"], "board_reuse":["-DFINAL_REUSE"],
                 "birth_vector":["-DFINAL_VECTOR"]}.get(name, [])
        source = name.split("_")[0] + "_test.cpp"
        run([*FLAGS, "-fsanitize=undefined", "-fno-sanitize-recover=all", *extra, source, "-o", out])
        result = run([out]).decode().strip()
        print(name, result, flush=True)
        return name, result

    with ThreadPoolExecutor(args.jobs) as pool:
        tests = dict(pool.map(unit, ["hot", "board", "board_frame", "board_reuse",
                                     "birth", "birth_vector", "policy", "rank"]))
        results = dict(pool.map(replay, dict.fromkeys(args.variants)))
    report = dict(compiler=run([CXX, "--version"]).decode().splitlines()[0],
                  replay_sha256=results, tests=tests, fixtures_per_build=9,
                  notes="Linux cooperative and serial development checks only. No GPU timings.")
    (root/"host.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")


if __name__ == "__main__":
    main()
