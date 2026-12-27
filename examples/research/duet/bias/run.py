"""Audit old transfers, then repeat the circuit and component tests on new hosts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__:
    from .. import components, panel
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import components
    import panel


ARMS = ("circuit level_-48 intact policy_uptake blank noise_a noise_b noise_both cut "
        "ordinary_32 ordinary_-48 ordinary_full").split()
REPLAY = ["hard", *ARMS[:4]]
HEADER = components.HEADER + "ticks rest movement attack late_births late_breeders".split() + panel.HEADER[27:]


def host(i):
    return 880000009 + 2087 * i


def expected_rows(source, parts):
    data = panel.load(source)
    with parts.open() as f:
        reader = csv.reader(f)
        if next(reader) != components.HEADER:
            raise ValueError("unexpected component header")
        expected = []
        for i in range(panel.N):
            rows = [next(reader) for _ in components.ORDER]
            components.check(rows, i, data, False)
            expected.append([rows[components.ORDER.index(name)] for name in REPLAY])
        if next(reader, None) is not None:
            raise ValueError("extra component rows")
    return expected


def validate(i, rows):
    if len(rows) != len(ARMS):
        raise ValueError("incomplete recipient group")
    seed, _, a, b = panel.seeds(i)
    for name, row in zip(ARMS, rows):
        if len(row) != len(HEADER) or row[:5] != list(map(str, (seed, host(i), a, b, name))):
            raise ValueError("recipient identity mismatch")
        r = dict(zip(HEADER[5:], map(int, row[5:])))
        gathers = sum(r[k] for k in ("ggg", "ggb", "gbg", "gbb"))
        if (min(int(x) for x in row[5:-6]) < 0 or r["mutations"] or r["alive"] > 512
                or r["breeders"] > r["births"] or r["late_breeders"] > r["breeders"]
                or not r["late_breeders"] <= r["late_births"] <= r["births"]
                or r["ticks"] > 1800 or (r["alive"] and r["ticks"] != 1800)
                or (r["ticks"] <= 1024 and r["late_births"])
                or not 2*r["births"] <= r["decisions"] <= 512*r["ticks"]
                or gathers + r["rest"] + r["movement"] + r["attack"] != r["decisions"]
                or sum(r[k] for k in ("gg", "gb", "bg", "bb")) != r["decisions"]
                or any(r["g"+k] > r[k] for k in ("gg", "gb", "bg", "bb"))
                or r["good"] > r["ggg"] or r["bad"] > gathers-r["ggg"]
                or not r["good"] <= r["earned"] <= 7*r["good"]
                or not r["bad"] <= r["lost"] <= 7*r["bad"]):
            raise ValueError(f"invalid recipient observations for {name}")
        measured = name in ARMS[:5] or name == "cut"
        if (r["ctx"] != (panel.DEN if measured else 0)
                or any(abs(int(x)) > r["ctx"] for x in row[-12:])
                or r["hit0"] - r["hit2"] != r["a2"] or r["hit0"] - r["hit1"] != r["b1"]
                or not 57*r["majority"] <= r["joint"] <= 56*(256+r["majority"])
                or r["joint"] > min(r["hit0"], *(r["ctx"]-r[f"hit{j}"] for j in (1, 2, 3)))
                or r["joint"] < r["hit0"] - r["hit1"] - r["hit2"] - r["hit3"]):
            raise ValueError("invalid action probe")
        if name == "cut" and (r["hit1"] != r["hit3"] or any(
                r[k] for k in ("joint", "a2", "a3", "b2", "b3"))):
            raise ValueError("feedback intervention failed")
    return rows


def run(expected, output, jobs):
    output.mkdir(exist_ok=False, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "recipient"
        subprocess.run(panel.FLAGS + [Path(__file__).with_name("recipient.cpp"), "-o", exe], check=True)

        def one(i):
            args = " ".join(map(str, (*panel.seeds(i), host(i)))) + "\n"
            out = subprocess.check_output([exe], input=args, text=True)
            rows = list(csv.reader(out.splitlines()))
            if rows[:len(REPLAY)] != expected[i]:
                raise ValueError(f"old recipient replay mismatch at origin {i}")
            return validate(i, rows[len(REPLAY):])

        partial = output / "hosts.part"
        with partial.open("x", newline="") as f, ThreadPoolExecutor(jobs) as pool:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(HEADER)
            for i, rows in enumerate(pool.map(one, range(panel.N)), 1):
                writer.writerows(rows)
                f.flush()
                if i == 1 or i % 8 == 0:
                    print(f"{i}/{panel.N} matched origins", flush=True)
        partial.rename(output / "hosts.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("locked", type=Path)
    p.add_argument("parts", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--jobs", type=int, default=2, choices=[1, 2])
    args = p.parse_args()
    run(expected_rows(args.locked, args.parts), args.output, args.jobs)
