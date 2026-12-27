"""Follow recipient-born IDs until first reproduction in four development cases."""
import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import tempfile

if __package__:
    from . import check
else:
    import check

KEY = ["seed", "host", "mode", "start"]
BREEDERS = KEY + ("uid born paid age good bad earned lost actions movement signed_food net "
                  "after_payment").split()
WINDOWS = KEY + "births first repeated prior reused alive".split()
STAGES = ["full_" + str(k) for k in (128,224,288,320,352,384)]
STAGES += ["full_own_start", "full_own", "full_ongoing_start", "full_ongoing"]


def compile_ledger(tree):
    for file in check.FILES:
        (tree/file).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(check.ROOT/file, tree/file)
    study = tree/check.STUDY
    sense = study/"sense.hpp"
    code = check.once(sense.read_text(), "struct Rig {",
                      "void finance_tick(State&,const std::uint64_t*,const int*,"
                      "const int*,const int*,const int*);\nstruct Rig {")
    code = check.once(code, "        }\n        assert(long(w.header()[kBirthCount]-births)",
                      "            finance_tick(z,uid,old_site,old,actions,intake);\n"
                      "        }\n        assert(long(w.header()[kBirthCount]-births)")
    sense.write_text(code)
    code = (check.ROOT/check.STUDY/"earned.cpp").read_text()
    code = check.once(code, '{"full","asym","static"}', '{"full"}')
    code = check.once(code, "            auto p=std::make_unique<State>(*garden);",
                      "            if (mode!=own || period!=8) return;\n"
                      "            auto p=std::make_unique<State>(*garden);")
    code = check.once(code, "                    rig.play(", "                    ledger.begin("
                      "seed,host,name,step);\n                    rig.play(")
    code = check.once(code, "                    emit(*p,rig,", "                    ledger.end(*p);\n"
                      "                    emit(*p,rig,")
    (study/"earned.cpp").write_text(code)
    exe = tree/"ledger"
    subprocess.run(check.FLAGS + ["-I", study, Path(__file__).with_suffix(".cpp"), "-o", exe],
                   check=True)
    return exe


def run(root):
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root.resolve()) as tmp:
        tree = Path(tmp)
        exe = compile_ledger(tree)
        with (tree/"breeders.csv").open("w") as f, (tree/"windows.csv").open("w") as g, (
                tree/"earned-stages.csv").open("w") as h:
            first, windows, stages = [csv.writer(file, lineterminator="\n") for file in (f,g,h)]
            first.writerow(BREEDERS)
            windows.writerow(WINDOWS)
            for i in range(4):
                seed, host = 1050000013+2111*i, 1060000019+2179*i
                data = f"{seed} {host} 8 8\n"
                raw = subprocess.check_output([exe], input=data, text=True)
                observed = []
                for row in csv.reader(raw.splitlines()):
                    if row[0] == "first":
                        first.writerow(row[1:])
                    elif row[0] == "window":
                        windows.writerow(row[1:])
                    else:
                        observed.append(row[4])
                        stages.writerow(row)
                if observed != STAGES:
                    raise ValueError(f"{seed} unexpected schedule")
                print("Completed", seed, flush=True)
        for name in ("breeders.csv", "windows.csv", "earned-stages.csv"):
            (tree/name).replace(root/name)


def score(root):
    from collections import defaultdict
    from statistics import median

    def read(name):
        with (root/name).open() as f:
            for row in csv.DictReader(f):
                yield {k: v if k == "mode" else int(v) for k,v in row.items()}

    def identity(r):
        return tuple(r[k] for k in KEY)

    groups = defaultdict(list)
    seen = set()
    for r in read("breeders.csv"):
        key = (r["host"], r["mode"], r["uid"])
        if (key in seen or r["signed_food"] != r["earned"]-r["lost"]
                or r["net"] != r["signed_food"]-r["actions"]-r["movement"]
                or r["after_payment"] != 15+r["net"]
                or not r["start"] <= r["born"] < r["paid"] < (1800 if not r["start"] else 7200)
                or r["age"] != r["paid"] - r["born"]):
            raise ValueError(f"{key} invalid first reproduction")
        seen.add(key)
        groups[identity(r)].append(r)

    def describe(windows, rows):
        def total(k):
            return sum(w[k] for w in windows)
        if total("first") != len(rows) or 2*total("births") != (
                len(rows)+total("prior")+total("repeated")):
            raise ValueError("parent count mismatch")
        out = {k: total(k) for k in ("births", "first", "repeated", "prior")}
        for k in ("signed_food", "net", "age", "good", "bad"):
            x = sorted(r[k] for r in rows)
            out[k+"_median"] = median(x)
            if k in ("age", "signed_food", "net"):
                out[k+"_min"] = x[0]
                out[k+"_p05"] = x[(len(x)-1)//20]
                out[k+"_p95"] = x[(len(x)-1)*19//20]
            if k in ("signed_food", "net"):
                out[k+"_zero_or_less"] = sum(v<=0 for v in x)
                out[k+"_one"] = x.count(1)
                out[k+"_ge15"] = sum(v>=15 for v in x)
                out[k+"_ge30"] = sum(v>=30 for v in x)
        return out

    stats = []
    windows = list(read("windows.csv"))
    if len(windows) != 16 or len(groups) != 16:
        raise ValueError("incomplete windows")
    for mode in ("own", "ongoing"):
        for start in (0, 1800):
            selected = [w for w in windows if w["mode"] == mode and w["start"] == start]
            if len(selected) != 4:
                raise ValueError("unbalanced cells")
            pooled = []
            for w in selected:
                rows = groups[identity(w)]
                stats.append(dict(seed=w["seed"], mode=mode, start=start, **describe([w],rows)))
                pooled.extend(rows)
            stats.append(dict(seed="all", mode=mode, start=start, **describe(selected,pooled)))
    with (root/"payments.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--score-only", action="store_true")
    args = p.parse_args()
    if not args.score_only:
        run(args.output)
    score(args.output)
