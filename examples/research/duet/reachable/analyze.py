"""Check the exact A2/B3 decision rule at every establishment curve-3 founder."""
import argparse
import csv
from pathlib import Path

import numpy as np

if __package__:
    from . import recover
else:
    import recover

TRITS = 3 ** np.arange(4)
STATES = np.arange(81)[:, None] // TRITS % 3 - 1
ZERO = 40
WORDS = np.arange(64)  # low pair = newest. Set A bit (2) or B bit (1) means bad.
SAFE = (WORDS & 24) == 0  # favorable A2 (bit 8) and B3 (bit 16)
ENERGIES = tuple(range(8, 57, 8))
METRICS = ("decodes", "both_bits", "single", "chain", "grid_all", "grid_only", "older_failure",
           "exact_any", "exact_all", "exact_all_chain", "exact_all_multi",
           *(f"e{e}" for e in ENERGIES))


def transitions(g, a, b):
    """Independently reconstruct each C++ state transition from the summed copies."""
    signs = np.array([[a, b], [a, -b], [-a, b], [-a, -b]])
    terms = np.einsum("sq,fqi->fsi", signs, g[:, :8].reshape(-1, 2, 4))
    feedback = np.einsum("fij,hj->fhi", g[:, 8:24].reshape(-1, 4, 4), STATES)
    return (np.sign(terms[:, None] + feedback[:, :, None]) + 1) @ TRITS


def read(path, alive, a, b):
    with path.open() as f:
        rows = list(csv.reader(f))
    if (len(rows) != 256 or any(len(r) != 114 or len(r[106]) != 648 or
                                any(len(s) != 81 for s in r[107:]) for r in rows)):
        raise ValueError(f"{path} has incomplete founder records")
    uid, source = np.array([r[:2] for r in rows], dtype=int).T
    copies = np.array([r[2:106] for r in rows], dtype=int).reshape(-1, 2, 52)
    if (set(uid) != set(range(1, 257)) or np.any(abs(copies) > 3) or
            (alive and np.any(source <= 0)) or (not alive and (source.any() or copies.any()))):
        raise ValueError(f"{path} has invalid founder IDs, sources or alleles")

    def digits(strings, limit):
        x = np.frombuffer("".join(strings).encode("ascii"), dtype=np.uint8).astype(int) - 48
        if np.any((x < 0) | (x > limit)):
            raise ValueError(f"invalid digits in {path}")
        return x

    tr = digits((r[106] for r in rows), 9).reshape(-1, 81, 4, 2) @ [10, 1]
    actions = digits((s for r in rows for s in r[107:]), 6).reshape(-1, 7, 81).transpose(0, 2, 1)
    if not np.array_equal(tr, transitions(copies.sum(axis=1), a, b)):
        raise ValueError(f"transition mismatch in {path}")
    return zip(uid, source, tr, actions)


def chain(codes):
    """First matching ordered unit triple, allowing sign flips in each unit."""
    def good(bit):
        return 1 - 2 * ((WORDS & bit) != 0)

    hidden = STATES[codes]
    path = []
    for target in (good(1), np.sign(good(2)+good(4)), np.sign(good(8)+good(16))):
        positive = (hidden == target[None, :, None]).all(axis=(0, 1))
        negative = (hidden == -target[None, :, None]).all(axis=(0, 1))
        matches = np.flatnonzero(positive | negative)
        if not len(matches):
            return ""
        i = matches[0]
        path.append(("+" if positive[i] else "-") + str(i))
    # No unit can match two of these distinct functions, even up to sign.
    return " ".join(path)


def inspect(tr, actions):
    """All reachable prefixes followed by every sequence of three sign pairs."""
    reachable = np.array([ZERO])
    while True:
        targets = np.unique(tr[reachable])
        expanded = np.union1d(targets, [ZERO])
        if len(expanded) == len(reachable):
            break
        reachable = expanded

    codes = reachable[:, None]
    for shift in (4, 2, 0):
        codes = tr[codes, (WORDS >> shift) & 3]
    outcomes = [set(codes[:, (WORDS & 24) == pair].flat) for pair in (0, 8, 16, 24)]
    unsafe = set.union(*outcomes[1:])
    decodes = outcomes[0].isdisjoint(unsafe)
    both = len(set.union(*outcomes)) == sum(map(len, outcomes))
    single = decodes and any(set(good).isdisjoint(bad) for good, bad in
                             zip(STATES[list(outcomes[0])].T, STATES[list(unsafe)].T))
    path = chain(codes) if decodes else ""

    correct = ((actions[codes] == 5) == SAFE[None, :, None]).all(axis=1)
    exact = correct.all(axis=0)
    # A prefix of one pair gives the previous four-pair grid. Targets include
    # precisely the states reachable by a nonempty prefix, even if zero recurs.
    grid_all = correct[np.isin(reachable, tr[ZERO])].all()
    older = grid_all and not correct[np.isin(reachable, targets)].all()
    if exact.any() and not decodes:
        raise AssertionError("an exact action would decode the conjunction")
    return dict(reachable=len(reachable), path=path, decodes=int(decodes), both_bits=int(both),
                single=int(single), chain=int(bool(path)), grid_all=int(grid_all),
                grid_only=int(grid_all and not exact.all()),
                older_failure=int(older), exact_any=int(exact.any()), exact_all=int(exact.all()),
                exact_all_chain=int(exact.all() and bool(path)),
                exact_all_multi=int(exact.all() and not single),
                **{f"e{e}": int(x) for e, x in zip(ENERGIES, exact)})


def write(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def analyze(panel, folder):
    blocks = recover.expected(panel)
    with (folder / "replay.csv").open() as f:
        if list(csv.reader(f)) != [recover.bridge.HEADER, *(r for b in blocks for r in b)]:
            raise ValueError("incomplete replay or mismatched panel")
    founders, origins = [], []
    for i, block in enumerate(blocks):
        seed, host, a, b = map(int, block[0][:4])
        alive, final = int(block[-2][6]), int(block[-1][6])
        agents = [dict(index=i, uid=uid, source=source, **inspect(tr, action))
                  for uid, source, tr, action in read(folder / f"{i:03d}.csv", alive, a, b)]
        counts = {k: sum(q[k] for q in agents) for k in METRICS}
        if not alive and any(counts.values()):
            raise AssertionError("unexpected memory in an empty fallback")
        origins.append(dict(index=i, seed=seed, host=host, a=a, b=b, donor_alive=alive,
                            final_alive=final, donors=len({q["source"] for q in agents} - {0}), **counts))
        founders.extend(agents)
    write(folder / "founders.csv", founders)
    write(folder / "origins.csv", origins)
    print("metric,founders,origins,origins_with_surviving_host")
    for k in METRICS:
        present = [q for q in origins if q[k]]
        print(k, sum(q[k] for q in origins), len(present),
              sum(q["final_alive"] > 0 for q in present), sep=",")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    analyze(args.panel, args.folder)
