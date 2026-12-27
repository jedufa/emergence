"""Audit per-site hazards and independently silence tick parity at scoring."""
import argparse
import csv
from math import sqrt
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
if not __package__:
    sys.path.insert(0, str(REPO))
from examples.research.duet.experience.aperiodic import study


def calendar(seeds):
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work)/"calendar"
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O3",
                        "-DDUET_UNITS=2", HERE/"calendar.cpp", "-o", exe], check=True)
        text = subprocess.check_output([exe], input="".join(f"{s}\n" for s in seeds), text=True)
    names = ["mild_one", "mild_two", "continuing_two", "fresh_one", "fresh_two"]
    for label, row in zip(names, csv.reader(text.splitlines()), strict=True):
        n, bad, even, *values = map(int, row[1:])
        periods = 57600 if label.startswith("mild") else 14400
        sites = len(seeds)*16
        if row[0] != label or len(values) != 16 or n != periods*sites:
            raise ValueError("invalid field total")
        result = dict(phase=label, observations=n, spoiled=bad, even=even,
                      risk=bad/n, even_minus_odd=2*(2*even-bad)/n)
        for k in range(3):
            m, x, y, xy = values[4*k:4*k+4]
            if m != n-(k+1)*sites or not (0 <= xy <= min(x, y) <= max(x, y) <= m):
                raise ValueError("invalid lag count")
            result[f"lag{k+1}"] = (m*xy-x*y)/sqrt(x*(m-x)*y*(m-y))
        pn, pn_bad, np, np_bad = values[12:]
        if not (0 <= pn_bad <= pn and 0 <= np_bad <= np and 0 < pn+np <= n-2*sites):
            raise ValueError("invalid conditional counts")
        result.update(pn=pn, pn_risk=pn_bad/pn, np=np, np_risk=np_bad/np)
        yield result


def alternate(seed):
    # The direct build keeps the native packed coefficients and emits the
    # value zero for feature 14. The ordinary build removes its coefficients.
    native = Path("engine/perf/cuda_full_evolution_v2/native")
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        for path in (Path("examples/research"), native):
            shutil.copytree(REPO/path, folder/path,
                            ignore=shutil.ignore_patterns("__pycache__", ".git", "*.pyc"))
        cu = folder/native/"full_evolution_v2.cu"
        line = b"features[14] = static_cast<std::int8_t>((header[kNextAbsoluteTick] & 1u) ? 16 : -16);"
        content = cu.read_bytes()
        if content.count(line) != 1:
            raise ValueError("unexpected native parity definition")
        cu.write_bytes(content.replace(line, b"features[14] = 0;"))
        exe = folder/"direct"
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O2",
                        "-ftrivial-auto-var-init=pattern", "-DDUET_UNITS=2",
                        folder/HERE.relative_to(REPO)/"world.cpp", "-o", exe], check=True)
        text = subprocess.check_output([exe], input=f"{seed} clock 1\n", text=True)
    return study.validate((seed, "clock"), list(csv.reader(text.splitlines())), solo=True)


def direct(panel, index=0):
    seed = study.SEEDS[index]
    observed = alternate(seed)
    expected = dict(study.decode(panel, study.keys()))[seed, "masked"]
    for key, row in observed.items():
        if row != expected[key]:
            raise ValueError(f"direct parity mask disagrees at {key}")
    return len(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--direct", type=Path, help="first panel, also run the alternate feature build")
    args = cli.parse_args()
    if args.direct:
        print(f"Direct removal matched {direct(args.direct)} windows.", file=sys.stderr)
    results = list(calendar(study.SEEDS))
    writer = csv.DictWriter(sys.stdout, fieldnames=results[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
