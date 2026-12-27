"""Reproduce the selected timing exception, repeat one source and audit the probes."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

if __package__:
    from .. import recovery
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import recovery

SOURCE, ORIGINAL, A, B = recovery.seeds(80)
HOSTS = [ORIGINAL] + [995000053 + 1987*i for i in range(32)]
NORMAL = "flux a1 a3 a1_noise_a a1_noise_b a1_cut a1_b2".split()
ARCHIVED = "noise_a noise_b cut b0 b2".split()
REMOVE = "removed link removed_second both".split()
DUAL = "first_noise_a first_noise_b first_cut second_noise_a second_noise_b second_cut".split()
DOSE = ("one eight eight_control all all_control all_link all_a2 all_noise_a all_noise_b "
        "second second_control second_a2").split()


def layout(mode):
    for k in recovery.TRAIN:
        yield ORIGINAL, k
    for i, host in enumerate(HOSTS):
        if mode == "dual":
            arms = DUAL if 1 <= i <= 8 else []
        elif mode == "edited":
            arms = REMOVE + (DOSE if 1 <= i <= 8 else [])
        else:
            arms = NORMAL + (ARCHIVED if not i else [])
        for k in arms:
            yield host, k+"_start"
            yield host, k


def check(panel, path, mode):
    recovery.load(panel)
    with panel.open() as f:
        baseline = {r[5]: r for r in list(csv.reader(f))[1:]
                    if r[0] == str(SOURCE) and r[4] == "transport"}
    results = {}
    with path.open() as f:
        for (host, name), r in zip(layout(mode), csv.reader(f), strict=True):
            if (len(r) != len(recovery.HEADER) or
                    r[:6] != list(map(str, (SOURCE, host, A, B, "transport", name)))):
                raise ValueError(f"{path} dropped or reordered a row")
            if host == ORIGINAL and name in baseline and r != baseline[name]:
                raise ValueError(f"archived {name} did not replay")
            x = dict(zip(recovery.HEADER[6:], map(int, r[6:])))
            if (min(x.values()) < 0 or x["alive"] > 512 or x["breeders"] > x["births"]
                    or (name not in recovery.TRAIN and x["mutations"])
                    or sum(x[k] for k in ("gg", "gb", "bg", "bb")) != x["decisions"]):
                raise ValueError("invalid totals")
            if name not in recovery.TRAIN and not name.endswith("_start"):
                if not results[host, name+"_start"]["alive"] and (x["alive"] or x["decisions"]):
                    raise ValueError("recipient restarted")
            results[host, name] = x
    return results


def decisions(g, actions, feedback=True):
    """Test 64 words from empty state. A bad sign sets a bit. B1=1, A1=2, A2=8."""
    words = np.arange(64)
    h = np.zeros((len(g), 64, 3), dtype=int)
    rec = g[:, 6:15].reshape(-1, 3, 3)
    for shift in (4, 2, 0):
        pair = 1 - 2 * (((words[:, None] >> shift) & np.array([2, 1])) != 0)
        x = np.einsum("pq,fqi->fpi", pair, g[:, :6].reshape(-1, 2, 3))
        if feedback:
            x += np.einsum("fij,fpj->fpi", rec, h)
        h = np.sign(x)
    code = (h + 1) @ [1, 3, 9]
    return actions[np.arange(len(g))[:, None], code] == 5


def score(gather, a):
    """One exact four-way action pattern per matched background and energy."""
    c = np.arange(64)
    c = c[(c & (a | 1)) == 0]
    gg, gb, bg, bb = [gather[:, c | k] for k in (0, 1, a, a | 1)]
    return (gg & ~gb & ~bg & ~bb).sum(axis=(1, 2))


def triple(gather):
    """Only the all-good combination may trigger gathering in the eight-way test."""
    c = np.arange(64)
    c = c[(c & 11) == 0]
    ok = gather[:, c]
    for k in (1, 2, 3, 8, 9, 10, 11):
        ok &= ~gather[:, c | k]
    return ok.sum(axis=(1, 2))


def census(root, natural=None):
    with (root / "copies.csv").open() as f:
        data = np.array(list(csv.reader(f))[1:], dtype=int)
    if (data.shape != (554, 37) or (data[:, 0] != np.arange(554)).any()
            or np.abs(data[:, 1:]).max() > 3):
        raise ValueError("unexpected source chromosomes")
    copies = data[:, 1:]
    groups = defaultdict(list)
    with (root / "agents.csv").open() as f:
        for r in csv.DictReader(f):
            groups[int(r["host"]), r["arm"], int(r["tick"])].append(r)
    sizes = {(0, "source", 14400): 512}
    if natural is None:
        for host in HOSTS[1:9]:
            for k in (50, 59, 161, 196):
                sizes[host, f"pure{k}", 0] = 256
    for host in HOSTS if natural is not None else ():
        sizes[host, "fresh", 0] = 256
        for arm in ("flux", "a1"):
            for t, suffix in ((1800, "_start"), (7200, "")):
                n = natural[host, arm+suffix]["alive"]
                if n:
                    sizes[host, arm, t] = n
            if host == ORIGINAL:
                for t in range(128, 1025, 128):
                    sizes[host, arm, t] = len(groups[host, arm, t])
    if set(groups) != set(sizes):
        raise ValueError("incomplete census")
    summaries = []
    for (host, arm, t), rows in groups.items():
        n = len(rows)
        if (not n or n != sizes[host, arm, t] or len({r["uid"] for r in rows}) != n or
                any(len(r["actions"]) != 189 for r in rows)):
            raise ValueError("missing agent")
        pair = np.array([[r["left"], r["right"]] for r in rows], dtype=int)
        if arm.startswith("pure") and not (pair == int(arm[4:])).all():
            raise ValueError("unexpected homozygote")
        if pair.min() < 0 or pair.max() >= len(copies):
            raise ValueError("unrecognized copy")
        act = np.frombuffer("".join(r["actions"] for r in rows).encode("ascii"), np.uint8) - 48
        if act.max() > 6:
            raise ValueError("invalid action")
        act = act.reshape(-1, 7, 27).transpose(0, 2, 1)
        g = copies[pair].sum(axis=1)
        chosen = decisions(g, act)
        a1, a2 = score(chosen, 2), score(chosen, 8)
        cut = score(decisions(g, act, False), 2)
        totals = np.bincount(pair.ravel(), minlength=len(copies))
        r = dict(host=host, arm=arm, tick=t, alive=n, top=totals.argmax(), count=totals.max())
        r["triple_rate"] = triple(chosen).mean() / 56
        # Index unfavorable signs in the order A2,A1,B1.
        for k in (0, 1, 2, 3, 8, 9, 10, 11):
            bits = "".join("b" if k & bit else "g" for bit in (8, 2, 1))
            r[bits] = chosen[:, (np.arange(64) & 11) == k].mean()
        for k in (50, 161):
            r[f"copy{k}"] = totals[k]
            r[f"homo{k}"] = (pair == k).all(axis=1).sum()
        for prefix, values in (("a1", a1), ("a2", a2), ("a1_cut", cut)):
            r[prefix+"_rate"] = values.mean() / 112
            r[prefix+"_majority"] = (values > 56).sum()
            r[prefix+"_perfect"] = (values == 112).sum()
        summaries.append(r)
    return summaries


def run(root):
    root.mkdir(exist_ok=False, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "anomaly"
        subprocess.run(recovery.panel.FLAGS + [Path(__file__).with_name("replay.cpp"), "-o", exe], check=True)
        for option, name in ((root.resolve(), "worlds"), ("--challenge", "edited")):
            with (root / (name+".csv")).open("x") as f:
                subprocess.run([exe, option], stdout=f, check=True)
        folder = root.resolve() / "dual"
        folder.mkdir()
        with (folder / "worlds.csv").open("x") as f:
            subprocess.run([exe, folder, "--dual"], stdout=f, check=True)


def audit(panel, root):
    natural = check(panel, root / "worlds.csv", "natural")
    edited = check(panel, root / "edited.csv", "edited")
    dual = check(panel, root / "dual/worlds.csv", "dual")
    rows = census(root, natural)
    dual_rows = census(root / "dual")
    if dual_rows[0] != rows[0] or rows[0]["arm"] != "source":
        raise ValueError("the donor probe changed")
    rows.extend(dual_rows[1:])
    with (root / "census.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("arm,original_alive,original_late_breeders,fresh_alive,fresh_n,fresh_mean_late_breeders")
    for d, arms in ((natural, NORMAL + ARCHIVED), (edited, REMOVE + DOSE), (dual, DUAL)):
        for arm in arms:
            original = d.get((ORIGINAL, arm), {})
            reps = [d[h, arm] for h in HOSTS[1:] if (h, arm) in d]
            print(arm, original.get("alive", ""), original.get("breeders", ""),
                  sum(x["alive"] > 0 for x in reps), len(reps),
                  np.mean([x["breeders"] for x in reps]) if reps else "", sep=",")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--score-only", action="store_true")
    args = p.parse_args()
    if not args.score_only:
        run(args.output)
    audit(args.panel, args.output)
