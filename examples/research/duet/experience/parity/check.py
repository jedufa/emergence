"""Differential replay of fee-15 cases from eligibility.py --split."""
import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[5]
STUDY = Path("examples/research/duet/experience")
NATIVE = Path("engine/perf/cuda_full_evolution_v2/native")
FILES = (NATIVE / "full_evolution_v2.cu", NATIVE / "serial_host_v1.hpp",
         STUDY.parent.parent / "w32_study.hpp", STUDY.parent / "model.hpp",
         STUDY.parent / "flux.hpp", STUDY / "sense.hpp", STUDY / "report.hpp",
         STUDY / "eligibility.cpp")
FLAGS = ["g++", "-std=c++20", "-O3", "-fno-strict-aliasing", "-pthread"]


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"source changed at {old!r}")
    return text.replace(old, new)


def compile_pair(root):
    source = Path(__file__).with_suffix(".cpp")
    objects = []
    for direct in (0, 1):
        tree = root / str(direct)
        for file in FILES:
            (tree/file).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(ROOT/file, tree/file)
        cu = tree / NATIVE / "full_evolution_v2.cu"
        sense = tree / STUDY / "sense.hpp"
        code = sense.read_text()
        if direct:
            # Three literal changes, serial reference only. Keep eligibility at 31.
            kernel = cu.read_text()
            for parent in ("leader", "parent_b"):
                kernel = once(kernel, f"energy[{parent}] - 30", f"energy[{parent}] - 15")
            kernel = once(kernel, "energy[child] = (capability_mask & kBalancedTransfer) ? 60 : 80;",
                          "energy[child] = (capability_mask & kBalancedTransfer) ? 30 : 80;")
            cu.write_text(kernel)
            start = code.index("            if (economy.fee<30) {")
            end = code.index("            z.by_id.resize(", start)
            code = code[:start] + code[end:]
            code = once(code, "assert(e[j]==60);", "assert(e[j]==30);")
            code = once(code, "e[j]=std::int16_t(economy.credit);", "")
        code = once(code, "struct Rig {",
                    "struct Rig; void sample(Rig&,State&,int*,int*,int*);\nstruct Rig {")
        code = once(code, "        }\n        assert(long(w.header()[kBirthCount]-births)",
                    "            sample(*this,z,old_site,actions,intake);\n"
                    "        }\n        assert(long(w.header()[kBirthCount]-births)")
        sense.write_text(code)
        driver = tree / STUDY / "eligibility.cpp"
        code = driver.read_text().split("int main() {")[0]
        if direct:
            code = once(code, "            std::cout << rule", "            return;\n            std::cout << rule")
        driver.write_text(code)
        obj = tree/"lane.o"
        subprocess.run(FLAGS + ["-DEXPENSE", "-DSPLIT", f"-DDIRECT={direct}", "-I", tree/STUDY,
                                "-c", source, "-o", obj], check=True)
        objects.append(obj)
    exe = root/"pair"
    subprocess.run(FLAGS + [source, *objects, "-o", exe], check=True)
    return exe


def run(output, split=None):
    output.mkdir(exist_ok=True, parents=True)
    expected = []
    if split:
        with split.open() as f:
            reader = csv.reader(f)
            header = next(reader)
            expected = [r for r in reader if r[:2] == ["4", "31"] and r[3:6] == ["30", "1", "15"]]
        if len(expected) != 72:
            raise ValueError("expected 72 selected records in split.csv")
    totals = []
    observations = []
    with tempfile.TemporaryDirectory(dir=output.resolve()) as tmp:
        exe = compile_pair(Path(tmp))
        for i in range(4):
            seed, host = 1050000013+2111*i, 1060000019+2179*i
            for cutoff in (32, 40):
                result = subprocess.run([exe], text=True, capture_output=True,
                                        input=f"{seed} {host} {cutoff}\n", timeout=180)
                if result.returncode:
                    raise RuntimeError(f"{seed} cutoff {cutoff} failed. {result.stderr}")
                rows = list(csv.reader(result.stdout.splitlines()))
                counts = list(map(int, result.stderr.strip().split(",")))
                if (len(rows) != 9 or counts[:3] != [seed, host, cutoff]
                        or counts[3:6] != [sum(int(r[j]) for r in rows) for j in (15, 16, 12)]
                        or counts[7] <= 0 or counts[8] != 31 or counts[10] <= 0):
                    raise ValueError(f"unexpected event coverage for {seed}, cutoff {cutoff}")
                observations.extend(rows)
                totals.append(counts)
                print(seed, cutoff, counts[3], "matching ticks", flush=True)
    if split and observations != expected:
        raise ValueError("differences from archived eligibility split")
    with (output/"coverage.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow("seed host cutoff ticks decisions births deaths reused min_balance "
                        "max_balance at_threshold oldest_parent".split())
        writer.writerows(totals)
    with (output/"stages.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        if split:
            writer.writerow(header)
        writer.writerows(observations)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--split", type=Path, help="existing eligibility split CSV for independent replay check")
    args = p.parse_args()
    run(args.output, args.split)
