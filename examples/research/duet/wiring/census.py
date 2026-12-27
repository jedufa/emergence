"""Enumerate counterfactual decisions, then close the ternary state graph."""
import argparse
import csv
from pathlib import Path
import numpy as np

if __package__:
    from .replay import CASES
else:
    from replay import CASES


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def inputs(folder, n):
    copies, native = read(folder / "copies.csv"), read(folder / "native.csv")
    donor = {r["uid"]: list(r.values())[2:] for r in read(folder / "source.csv")}
    assert len(donor) == 512
    assert all(list(r.values())[3:] == donor[r["source"]] for r in copies)
    ids = np.array([int(r["uid"]) for r in copies])
    assert len(set(ids)) == len(copies) == 256
    assert [(int(r["uid"]), int(r["energy"])) for r in native] == [
        (u, e) for u in ids for e in range(8, 57, 8)]
    genes = np.array([[int(v) for v in list(r.values())[3:]] for r in copies])
    assert abs(genes).max() <= 3
    g = genes.reshape(256, 2, n*n + 9*n).sum(axis=1)
    base = np.array([[int(v) for v in list(r.values())[2:9]] for r in native])
    actions = np.array([[int(v) for v in r["actions"]] for r in native])
    return ids, g, base.reshape(256, 7, 7), actions.reshape(256, 7, 3**n).transpose(0, 2, 1)


def machine(g, n, a, b, base, lesion="intact"):
    """States use unit 0 as least significant trit. Input bits mark bad signs."""
    x = g[:, :2*n].reshape(-1, 2, n).copy()
    r = g[:, 2*n:2*n+n*n].reshape(-1, n, n).copy()
    y = g[:, 2*n+n*n:].reshape(-1, 7, n).copy()
    if lesion == "cut":
        r[:] = 0
    elif lesion.startswith("r"):
        i, j = map(int, lesion[1:])
        r[:, i, j] = 0
    elif lesion.startswith("u"):
        i = int(lesion[1])
        x[:, :, i] = r[:, i, :] = r[:, :, i] = y[:, :, i] = 0
    else:
        assert lesion == "intact"
    weights = 3**np.arange(n)
    h = np.arange(3**n)[:, None] // weights % 3 - 1
    signals = np.array([[a, b], [a, -b], [-a, b], [-a, -b]])
    terms = np.einsum("sq,fqi->fsi", signals, x)
    feedback = np.einsum("fij,hj->fhi", r, h)
    t = (np.sign(terms[:, None] + feedback[:, :, None]) + 1) @ weights
    scores = 96 * np.einsum("fkj,hj->fhk", y, h)
    actions = (base[:, None] + scores[:, :, None]).argmax(axis=-1)
    return h, t, actions


def follow(t, histories, ticks, initial):
    # Each two-bit symbol encodes unfavorable A (high bit) and B (low bit).
    state = initial
    for lag in reversed(range(ticks)):
        state = t[np.arange(len(t))[:, None], state, (histories >> (2*lag)) & 3]
    return state


def four_ticks(t, actions):
    """For each founder, cross every input pair at each of four lags."""
    words = np.arange(256)
    codes = follow(t, words, 4, t.shape[1] // 2)
    gather = actions[np.arange(len(actions))[:, None], codes] == 5
    results = {}
    for stream, bit, other in [("A", 2, 16), ("B", 1, 8)]:
        for lag in range(4):
            flip = bit << (2*lag)
            controls = words[(words & (flip | other)) == 0]
            plus = gather[:, controls]
            minus = gather[:, controls | flip]
            # Integer numerators preserve exact ties when comparing lags.
            effect = (plus.sum(axis=(1, 2)) - minus.sum(axis=(1, 2))) / (64 * 7)
            results[stream + str(lag+1)] = effect
            if stream == "B":
                joint = plus & ~minus & ~gather[:, controls | other] & ~gather[:, controls | other | flip]
                results[f"joint{lag+1}"] = joint.mean(axis=(1, 2))
                if lag == 2:
                    results["grid_energies"] = joint.all(axis=1).sum(axis=1)
    for stream, true in (("A", 2), ("B", 3)):
        off = [abs(results[f"{stream}{i}"]) for i in range(1, 5) if i != true]
        results[stream + "_specific"] = results[f"{stream}{true}"] > np.maximum.reduce(off)
    return results


def route(branches):
    """Descriptive candidate chain selected after seeing the edge lesions."""
    edges = [(int(r["stage"][2]), int(r["stage"][1])) for r in branches
             if r["stage"].startswith("r") and len(r["stage"]) == 3 and not int(r["alive"])]
    paths = [(i, j, l) for i, j in edges for k, l in edges if j == k]
    if len(edges) != 2 or len(paths) != 1:
        raise ValueError("two single-edge extinctions no longer define one path")
    return paths[0]


def closure(h, t, actions, path):
    """Exhaust every possible prior state reachable from zero, at any age."""
    zero = len(h) // 2
    labels = np.arange(64)
    def good(bit):
        return 1 - 2 * ((labels & bit) != 0)
    targets = [good(1), np.sign(good(2)+good(4)), np.sign(good(8)+good(16))]
    safe = targets[-1] == 1
    rows = []
    for tr, act in zip(t, actions):
        reachable = np.array([zero])
        while True:
            enlarged = np.unique(np.r_[zero, tr[reachable].ravel()])
            if len(enlarged) == len(reachable):
                break
            reachable = enlarged
        codes = follow(tr[None], labels, 3, reachable[:, None])
        # Every prefix can be followed by every three-symbol suffix.
        gather = act[codes] == 5
        energies = (gather == safe[None, :, None]).all(axis=(0, 1))
        classes = [set(codes[:, (labels & 24) == i].flat) for i in (0, 8, 16, 24)]
        q = dict(reachable=len(reachable),
                 decodes=int(classes[0].isdisjoint(set.union(*classes[1:]))),
                 both_bits=int(len(set.union(*classes)) == sum(map(len, classes))),
                 exact_energies=int(sum(energies)),
                 energies=" ".join(str((i+1)*8) for i in np.flatnonzero(energies)))
        for key, unit, truth in zip(("input_B", "join", "delay"), path, targets):
            values = h[codes, unit]
            q[key] = int((values == truth).all()) - int((values == -truth).all())
        q["chain"] = int(all(q[k] != 0 for k in ("input_B", "join", "delay")))
        rows.append(q)
    return rows


def witness(tr, action):
    """Find an older prefix that breaks a perfect four-pair grid."""
    zero = len(tr) // 2
    suffixes = np.arange(256)
    safe = (suffixes & 24) == 0
    queue = [(zero, [])]
    seen = {zero}
    for state, prefix in queue:
        end = follow(tr[None], suffixes, 4, state)[0]
        errors = (action[end] == 5) != safe[:, None]
        if not prefix:
            assert not errors.any()
        elif errors.any():
            i, e = np.argwhere(errors)[0]
            suffix = [(i >> j) & 3 for j in (6, 4, 2, 0)]
            names = ("GG", "GB", "BG", "BB")
            return dict(energy=(e+1)*8, prefix=" ".join(names[v] for v in prefix),
                        suffix=" ".join(names[v] for v in suffix),
                        expected_gather=int(safe[i]), actual_action=action[end[i], e])
        for v, new in enumerate(tr[state]):
            if new not in seen:
                queue.append((new, prefix + [v]))
                seen.add(new)
    raise ValueError("an expected counterexample is missing")


def census(folder, n, a, b):
    ids, g, base, expected = inputs(folder, n)
    branches = read(folder / "branches.csv")
    path = route(branches)
    rows = []
    for row in branches:
        label = row["stage"]
        if label not in ("intact", "cut") and not (
                len(label) in (2, 3) and label[0] in "ru" and label[1:].isdigit()):
            continue
        h, t, action = machine(g, n, a, b, base, label)
        stats = four_ticks(t, action)
        if label == "intact":
            np.testing.assert_array_equal(action, expected)
            recorded = np.loadtxt(folder / "transitions.csv", delimiter=",", skiprows=1, dtype=int)
            np.testing.assert_array_equal(recorded[:, 0], np.repeat(ids, len(h)))
            np.testing.assert_array_equal(recorded[:, 1], np.tile(np.arange(len(h)), len(ids)))
            np.testing.assert_array_equal(t, recorded[:, 2:].reshape(t.shape))
            detail = closure(h, t, action, path)
            examples = [dict(uid=ids[i], **witness(t[i], action[i])) for i, v in enumerate(detail)
                        if stats["grid_energies"][i] == 7 and v["exact_energies"] < 7]
            if examples:
                write(folder / "counterexamples.csv", examples)
            write(folder / "agents.csv", [
                dict(uid=u, **{k: v[i] for k, v in stats.items()}, **detail[i])
                for i, u in enumerate(ids)])
        if label == "cut":
            assert not np.any(stats["A2"]) and not np.any(stats["B3"])
        rows.append(dict(mode=label, alive=row["alive"], breeders=row["breeders"],
                         majority=int(sum(stats["joint3"] > .5)),
                         both_specific=int(sum(stats["A_specific"] & stats["B_specific"])),
                         **{k: v.mean() for k, v in stats.items()}))
    write(folder / "lesions.csv", rows)
    print(folder.name, "path", path, "strict conjunction", sum(r["decodes"] for r in detail),
          "chain", sum(r["chain"] for r in detail), "exact action",
          sum(r["exact_energies"] > 0 for r in detail), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    for seed, n, a, b in CASES:
        census(args.root / f"{seed}-{n}", n, a, b)
