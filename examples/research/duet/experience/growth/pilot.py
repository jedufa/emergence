"""Development only. Keys overlap earlier engineering runs."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import subprocess
import sys

INPUT = "seed model delay bound training high minimum cutoff structure initial cap grow shrink mu stages"
OUTPUT = ("ticks decisions good bad earned lost gathers risk altered checks probes different favors avoids same "
          "weak births breeders active wide deep silent links copied power silent_power masked largest oldest "
          "additions deletions point_changes up_attempts down_attempts max_birth")
HEADER = (INPUT + " stage " + OUTPUT).replace(" ", ",")


def design(group):
    keys = [1050000013 + 2111*i for i in range(4)]
    if group == "energy":
        for key, (kind, lag), rate, mode in product(keys, [(0, 1), (2, 2)], [8, 24], [0, 1, 2, 3]):
            yield key, kind, lag, 1023, 144, 384, 60, 64, mode, 1, 5, rate, rate, 8, 12
    elif group == "signal":
        for key, lag, risk, bound, mode in product(keys[:2], [2, 3, 4], [304, 400], [1, 1023], [0, 2]):
            yield key, 1, lag, bound, risk, 768, 60, 64, mode, 1, 6, 12, 12, 8, 12
    elif group == "long":
        for key, (kind, lag, risk, high), (rate, mode, point) in product(
                keys, [(0, 1, 144, 384), (2, 2, 144, 384), (1, 4, 336, 768), (1, 5, 336, 768)],
                [(12, 2, 8), (24, 0, 8), (24, 2, 12), (24, 0, 16)]):
            yield key, kind, lag, 1023, risk, high, 60, 64, mode, 1, 6, rate, rate, point, 24
    else:
        raise ValueError(group)


def run(exe, output, cases, jobs):
    def one(case):
        return subprocess.check_output([exe], input=" ".join(map(str, case))+"\n", text=True)
    with Path(output).open("x") as f, ThreadPoolExecutor(jobs) as pool:
        print(HEADER, file=f)
        for text in pool.map(one, cases):
            print(text, file=f, flush=True, end="")


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], design(sys.argv[3]), int(sys.argv[4]))
