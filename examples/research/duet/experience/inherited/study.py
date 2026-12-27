"""Build and run the fixed first-window pilot. See PLAN.md for scope."""
import argparse
import csv
from pathlib import Path
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
KEYS = [3300000041 + 32771*i for i in range(2048)]
GAINS = (0, 1, 2, 4, 8, 16, 32, 64)
RATES = (0, 16, 512, -1)  # -1 is the one-child diagnostic
EVENTS = "seed rate tick child a b donor roll proposal gain".split()
WINDOWS = ("seed rate nondefault first_unit first_path first_needed born empty_births empty_now loci_now "
           "first_birth first_descendant generations ticks decisions good bad earned lost gathers risk "
           "altered checks probes different favors avoids same weak births breeders active wide deep "
           "silent links copied power silent_power masked largest oldest additions deletions point_changes "
           "up_attempts down_attempts max_birth").split()


def compile_model(destination):
    subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O3",
                    "-DDUET_UNITS=2", HERE/"world.cpp", "-o", destination], check=True)


def run(folder, exe, keys):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"births.csv").open("x", newline="") as births, \
         (folder/"windows.csv").open("x", newline="") as windows:
        writers = {"E": csv.writer(births, lineterminator="\n"), "W": csv.writer(windows, lineterminator="\n")}
        writers["E"].writerow(EVENTS)
        writers["W"].writerow(WINDOWS)
        start = time.monotonic()
        for i in range(0, len(keys), 16):
            chunk = keys[i:i+16]
            rows = subprocess.check_output([exe], text=True, input="".join(f"{seed}\n" for seed in chunk))
            for tag, *row in csv.reader(rows.splitlines()):
                if len(row) != len(EVENTS if tag == "E" else WINDOWS):
                    raise ValueError(f"invalid {tag} width")
                writers[tag].writerow(row)
            births.flush()
            windows.flush()
            if (i+len(chunk))%128 == 0:
                print(f"{i+len(chunk)}/{len(keys)} after {time.monotonic()-start:.1f}s", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--one", choices=range(len(KEYS)), type=int, metavar="INDEX")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work)/"world"
        compile_model(exe)
        run(args.folder, exe, KEYS if args.one is None else [KEYS[args.one]])
