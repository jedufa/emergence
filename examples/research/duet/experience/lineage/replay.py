"""One retrospective W32 genealogy and one matched decision, using a fixed seed."""
import argparse
import csv
from functools import reduce
from hashlib import sha256
import json
from operator import xor
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "crosscheck"))
from test_diploid_oracle import OLD, MASK, clip, draws, layout, rotate, sign  # noqa: E402
sys.path.pop(0)

SEED = 2118258660
HEADER = ("seed task arm phase part start cap need w1 w2 w3 w4 w5 w6 d0 d1 d2 d3 d4 d5 d6 "
          "s1 s2 s3 s4 s5 s6 saturated ticks decisions good bad earned lost gathers risk altered "
          "checks probes different favors avoids same weak births breeders active wide deep silent "
          "links copied power silent_power masked largest oldest additions deletions point_changes "
          "up_attempts down_attempts max_birth").split()


def require(condition, error):
    if not condition:
        raise ValueError(error)


def tick_key(tick):
    """W32 semantic epoch 3, world 1, all seed and tick high words zero."""
    a = SEED ^ rotate(1, 13) ^ rotate(tick, 3) ^ 0x9e3779b9 ^ 3
    b = rotate(SEED, 11) ^ rotate(1, 19) ^ rotate(tick, 9) ^ 0xbb67ae85
    a = (a + rotate(b, 15)) & MASK
    b ^= rotate(a, 21)
    return (a + rotate(b, 9)) & MASK, b


def transmit(old, tick, uid, side):
    """Return chosen parent homolog, pre-resize edits, new width and retained loci."""
    key = tick_key(tick)
    donor = (reduce(xor, draws(key, 0x71cf02, uid)) >> side) & 1
    n = old["width"]
    labels = layout(n)
    genes = dict(zip(labels, map(int, old["loci"].split()), strict=True))
    changes = []
    tape = OLD + list(labels[22:])
    for off in range(0, len(tape), 4):
        words = draws(key, 0x71cf03, uid, side, off // 4)
        for label, word in zip(tape[off:off+4], words):
            if word % 1024 < 8 and label in genes:
                before = genes[label]
                genes[label] = clip(before + (1 if word & 1024 else -1), 3)
                if genes[label] != before:
                    changes.append(f"{labels.index(label)}:{before}>{genes[label]}")
    roll = draws(key, 0x71d101, uid, side)[0] % 1024
    width = max(1, min(6, n + int(roll < 24) - int(24 <= roll < 48)))
    loci = " ".join(str(genes.get(label, 0)) for label in layout(width))
    return donor, changes, width, loci


def verify_paths(rows, decision):
    """Check all actual copies, including unchanged steps and the shared prefix."""
    paths = [[], []]
    summary = []
    for r in rows:
        path = paths[r["terminal"]]
        require(r["step"] == len(path) and r["copy"] in (0, 1), "step or homolog mismatch")
        if not path:
            require(1 <= r["uid"] <= 256 and r["tick"] == -1 and not r["parent"]
                    and r["width"] == 1 and r["loci"].split() == ["0"]*10, "bad founder")
            r.update(resize=0, edits="")
        else:
            p = path[-1]
            require(p["uid"] == r["parent"] < r["uid"] and p["tick"] < r["tick"]
                    and p["copy"] == r["donor"] and r["other"] != p["uid"], "broken path")
            picked, edits, width, loci = transmit(p, r["tick"], r["uid"], r["copy"])
            require((picked, width, loci) == (r["donor"], r["width"], r["loci"]),
                    f"copy mismatch at UID {r['uid']} copy {r['copy']}")
            r.update(resize=width-p["width"], edits=" ".join(edits))
        path.append(r)
    for side, path in enumerate(paths):
        last = path[-1]
        require(last["uid"] == decision["uid"] and last["copy"] == side
                and last["tick"]+1+decision["age"] == decision["tick"]
                and last["other"] == paths[1-side][-1]["parent"], "terminal birth mismatch")
        first = next(r for r in path if r["resize"] == 1)
        summary.append(dict(founder=path[0]["uid"], copy=path[0]["copy"], steps=last["step"],
                            first_growth_uid=first["uid"], first_growth_tick=first["tick"],
                            additions=sum(r["resize"] > 0 for r in path),
                            deletions=sum(r["resize"] < 0 for r in path),
                            edits=sum(len(r["edits"].split()) for r in path),
                            width=last["width"], parent=last["parent"], donor=last["donor"]))
    shared = [a for a, b in zip(*paths) if (a["uid"], a["copy"]) == (b["uid"], b["copy"])]
    common = {k: shared[-1][k] for k in ("uid", "copy", "tick", "step")}
    return [p[-1]["loci"] for p in paths], summary, common


def score(decision, copies):
    """Reconstruct the expressed circuit, both histories and all seven native scores."""
    d = decision
    require(d["seed"] == SEED and d["tick"] % 19 == 7 and 68400 <= d["tick"] < 72000,
            "wrong origin or observation time")
    history = d["balances"]
    intake = d["previous_intake"]
    require(intake > 1 and history[-3] + intake - 1 == history[-2]
            and history[-1] + d["intake"] - 1 == d["ending"] and d["intake"] > 0,
            "unmatched harvest")
    genes = []
    for text in copies:
        values = list(map(int, text.split()))
        n = next(n for n in range(1, 7) if len(values) == len(layout(n)))
        genes.append(dict(zip(layout(n), values)))
    require(len(genes) == 2 and max(map(len, genes)) == len(layout(len(history))), "bad width")

    def get(*label):
        return sum(g.get(label, 0) for g in genes)

    units = []
    for i in range(len(history)):
        units.append(dict(sense=sign(get("input", i)),
                          incoming=[sign(get("edge", i, j)) for j in range(i)],
                          motor=[get("motor", i, k) for k in range(7)]))
    require(len(d["weights"]) == 112 and len(d["features"]) == 16, "native policy shape")
    base = [sum(x*w for x, w in zip(d["features"], d["weights"][i:i+16]))
            for i in range(0, 112, 16)]
    output = dict(units=units, native=base)
    for name in ("actual", "changed"):
        readings = history.copy()
        if name == "changed":
            readings[-3] = history[-2]+1+intake
        require(1 <= readings[-3] <= 1023, "out-of-range input")
        h = [0]*len(units)
        states = []
        for x in readings:
            h = [clip(u["sense"]*x + sum(a*b for a, b in zip(u["incoming"], h)), 1023)
                 for u in units]
            states.append(h)
        bonus = [96*sum(sign(v)*u["motor"][k] for v, u in zip(h, units)) for k in range(7)]
        totals = [b+c for b, c in zip(base, bonus)]
        require(totals.count(max(totals)) == 1, "tie outside this example")
        winner = totals.index(max(totals))
        require((winner == 5) == (name == "actual")
                and d[name] == dict(action=winner, h=h, bonus=bonus), "decision mismatch")
        output[name] = dict(readings=readings, states=states, totals=totals, action=winner)
    return output


def compare(rows, archive):
    with archive.open(newline="") as src:
        reader = csv.reader(src)
        require(next(reader, []) == HEADER, "unexpected archive header")
        selected, preceding = [], []
        for row in reader:
            if row[1:3] != ["alternating", "grow"]:
                continue
            if row[0] == str(SEED) and row[3] in ("source", "hard"):
                selected.append(row)
            if row[3:5] == ["hard", "4"] and len(preceding) < 3:
                preceding.append((int(row[0]), int(row[HEADER.index("active")])))
        require(preceding == [(2107671930, 0), (2073433583, 0), (SEED, 473)],
                "unexpected survival order")
        require(rows == selected, "archive counters differ")


def run(folder, growth, archive):
    witness = json.loads((HERE / "witness.json").read_text())
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        exe = Path(temp) / "trace"
        subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing", "-DDUET_UNITS=2",
                        "-I", growth, HERE / "trace.cpp", "-o", exe], check=True)
        text = subprocess.check_output([exe], cwd=folder, text=True)
    counters = (",".join(HEADER)+"\n"+text).encode()
    rows = list(csv.reader(text.splitlines()))
    require(len(rows) == 28 and sha256(counters).hexdigest() == witness["counters_sha256"],
            "28-row replay checksum mismatch")
    if archive:
        compare(rows, archive)
    (folder / "counters.csv").write_bytes(counters)
    raw = folder / "paths.csv"
    require(sha256(raw.read_bytes()).hexdigest() == witness["paths_sha256"], "path checksum mismatch")
    with raw.open(newline="") as f:
        paths = [{k: v if k == "loci" else int(v) for k, v in r.items()} for r in csv.DictReader(f)]
    decision = json.loads((folder / "decision.json").read_text())
    copies, summaries, shared = verify_paths(paths, decision)
    require(decision == witness["decision"] and copies == witness["copies"], "witness mismatch")
    report = dict(paths=summaries, shared=shared, scores=score(decision, copies))
    with (folder / "transmissions.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=paths[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(paths)
    (folder / "explanation.json").write_text(json.dumps(report, indent=2)+"\n")
    print(f"Verified 28 windows, {sum(r['steps'] for r in summaries)} path steps including "
          f"the shared prefix, and UID {decision['uid']} at tick {decision['tick']}.")
    for name in ("actual", "changed"):
        result = report["scores"][name]
        print(name, result["readings"], "=>", result["totals"], "action", result["action"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for the evidence")
    parser.add_argument("--archive", type=Path, help="also compare against growth/fresh.csv")
    parser.add_argument("--growth", type=Path, default=HERE.parent / "growth",
                        help="location of the frozen growth/ sources")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    run(args.output.resolve(), args.growth.resolve(), args.archive)
