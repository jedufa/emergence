"""Development only, on a separate Linux host. Exercise pool scheduling against the serial oracle."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from check_host import HERE, CUDA, FLAGS, VARIANTS
sys.path.insert(0, str(CUDA))
from final import bench

CASES = ["3957669562 1 4 4 4019913137", "3950000034 0 0 0 3950000034",
         "3957669562 1 0 0 3957669562", "3957669562 0 0 0 3957669562",
         "3957669562 2 2 0 3957669562", "3957669562 1 0 0 3957669562",
         "3950000034 0 0 4 3950000034", "3950081279 2 0 2 3950000034",
         "3950081279 1 3 3 3950000034"]
PANELS = [(1, 2, 17, 14, True), (63, 3, 121, 82, False),
          (64, 20, 1101, 33, False), (31, 2, 891, 32, True)]


def adapt():
    # Keep the actual scheduler body. Replace CUDA syntax at the launch
    # sites and use the exact same host primitives as the boundary replay.
    runner = (HERE / "runner.cu").read_text().replace("#include <cuda_runtime.h>", "")
    replay = (HERE / "replay.cpp").read_text().split("// Keep all fixtures")[0]
    body = runner[runner.index("using duet::Overlay;"):]
    body = body[:body.index("    void occupancy() {")] + "    void occupancy() {}\n" + body[body.index("    double dev_ms"):]
    body, count = re.subn(r"(\w+(?:<\w+>)?)<<<(.*?),kThreads>>>\(([^;]*?)\);",
                          r"emulate(\2,[&]{ \1(\3); });", body)
    if count != 11 or "<<<" in body:
        raise RuntimeError("CUDA launch list changed, review host adapter")
    return runner[:runner.index('#include "../protocol.hpp"')] + replay + '#include "pool_host.hpp"\n' + body


def command(args, **kw):
    return subprocess.check_output(args, cwd=HERE, timeout=600, **kw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True)
    code = root / "pool.cpp"
    code.write_text(adapt())
    oracle, obj = root / "oracle", root / "host.o"
    command([*FLAGS, "-DDUET_REFERENCE", CUDA / "reference.cpp", "-o", oracle])
    command([*FLAGS, "-c", CUDA / "reference.cpp", "-o", obj])
    plans = []
    for k, cap, prefix, challenge, reverse in PANELS:
        cases = [f"{c} {prefix} {challenge}" for c in (CASES[::-1] if reverse else CASES)]
        request = ("\n".join(cases)+"\n").encode()
        truth = command([oracle], input=request)
        rows = bench.backend._validate(cases, bench.backend.HEADER + truth.replace(b" ", b","))
        plans.append((k, cap, request, truth, rows))

    def test(name):
        folder = root / name
        folder.mkdir()
        binary = folder / "test"
        command([*FLAGS, "-I", HERE, *VARIANTS[name], code, obj, "-o", binary])
        records = []
        for k, cap, request, truth, rows in plans:
            panel = folder / str(k)
            panel.mkdir()
            path = panel / "stream.json"
            reply = command([binary, "--k", str(k)], input=request, env=dict(os.environ,
                            DUET_STREAM_STATS=str(path), DUET_STREAM_BUDGET_MIB=str(cap)))
            if reply != truth:
                raise RuntimeError(f"{name} K={k} output mismatch")
            _, executed, peak = bench.accounting(name, rows, panel, cap, k)
            stats = json.loads(path.read_bytes())
            if ((cap == 2 and stats["pools"] < 2) or
                    (k in (31,64) and not (stats["slot_exchanges"] and stats["extinct_roots"]))):
                raise ValueError(f"{name} K={k} missing coverage")
            records.append(dict(k=k, cap_mib=cap, slots=stats["pool_slots"], pools=stats["pools"],
                                swaps=stats["slot_exchanges"], dead=stats["extinct_roots"],
                                windows=stats["challenge_windows"], peak_bytes=peak,
                                executed_ticks=executed, sha256=sha256(reply).hexdigest()))
        print(name, "4/4 panels exact", flush=True)
        return name, records

    with ThreadPoolExecutor(args.jobs) as pool:
        report = dict(pool.map(test, dict.fromkeys(args.variants)))
    (root/"pool.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")


if __name__ == "__main__":
    main()
