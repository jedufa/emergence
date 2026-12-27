"""Follow-up transplant test with equal numbers of distinct network genotypes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile

import numpy as np

if __package__:
    from . import experiment as ex
    from ..paired import summarize
else:
    import experiment as ex
    from paired import summarize


PREFIX = "pool sampling distinct_correct distinct_other size digest".split()


def keys(i):
    return 816000019 + 2089 * i, 817000021 + 2141 * i, 818000023 + 2203 * i


def pools(i, genomes):
    """Deduplicate unordered pairs, retaining the first representative's phase."""
    seen = set()
    correct, other, all_pairs = [], [], []
    for row in genomes:
        pair = tuple(sorted((tuple(row[1:21]), tuple(row[21:]))))
        if pair not in seen:
            seen.add(pair)
            all_pairs.append(row)
            (correct if row[0] == 1 else other).append(row)
    sizes = len(correct), len(other)
    m = min(sizes)
    yield "census", sizes, genomes
    if not m:
        return
    rng = np.random.default_rng(keys(i)[2])
    for name, group in [("correct", correct), ("other", other), ("any", all_pairs)]:
        yield name, sizes, [group[j] for j in rng.permutation(len(group))[:m]]


def cases(i, genomes):
    seed, _, mapping = ex.confirm.seeds(i)
    host, draw, sampling = keys(i)
    for name, sizes, pool in pools(i, genomes):
        lines = "".join(" ".join(map(str, row)) + "\n" for row in pool)
        digest = sha256(lines.encode("ascii")).hexdigest()
        label = list(map(str, (name, sampling, *sizes, len(pool), digest)))
        text = f"{seed} {mapping} {len(pool)}\n{lines}{host} {draw} ordinary\n"
        yield label, text


def run(output, genomes, jobs):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "recipient"
        subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing",
                        Path(__file__).with_name("recipient.cpp"), "-o", exe], check=True)

        def one(i):
            rows = []
            for label, text in cases(i, genomes[i]):
                out = subprocess.check_output([exe], input=text, text=True)
                rows.extend(label + row for row in csv.reader(out.splitlines()))
            return rows

        with output.open("x", newline="") as f, ThreadPoolExecutor(jobs) as pool:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(PREFIX + ex.HEADER)
            for i, rows in enumerate(pool.map(one, range(ex.confirm.N)), 1):
                writer.writerows(rows)
                f.flush()
                if i % 16 == 0:
                    print(f"{i}/{ex.confirm.N} complete", flush=True)


def load(output, genomes, data):
    groups = []
    with output.open() as f:
        reader = csv.reader(f)
        if next(reader) != PREFIX + ex.HEADER:
            raise ValueError("invalid selection header")
        for i in range(ex.confirm.N):
            host, draw, _ = keys(i)
            mapping = ex.confirm.seeds(i)[2]
            origin = {}
            for label, _ in cases(i, genomes[i]):
                name = label[0]
                rows = [next(reader) for _ in ex.STOPS]
                if any(row[:len(PREFIX)] != label for row in rows):
                    raise ValueError(f"mismatched pool for origin {i}")
                block = [row[len(PREFIX):] for row in rows]
                ex.validate(i, [(host, draw, "ordinary")], block, data)
                state = {k: np.array([int(r[j]) for r in block])
                         for j, k in enumerate(ex.HEADER) if j >= 6}
                state["exact"] = state["pos" if mapping == 1 else "neg"]
                if name in ("correct", "other") and state["exact"][0] != (256 if name == "correct" else 0):
                    raise ValueError("invalid assigned genotypes")
                origin[name] = state
            if any(any(s[k][0] != origin["census"][k][0] for k in ("food", "waste", "empty"))
                   for s in origin.values()):
                raise ValueError("different initial worlds")
            groups.append(origin)
        if next(reader, None) is not None:
            raise ValueError("trailing rows")
    if len([g for g in groups if "correct" in g]) != 122:
        raise ValueError("wrong number of eligible origins")
    return groups


def report(groups):
    eligible = [g for g in groups if "correct" in g]
    print("All census draws surviving", sum(g["census"]["alive"][-1] > 0 for g in groups))
    print("Unavailable origins", [ex.confirm.seeds(i)[0] for i, g in enumerate(groups) if "correct" not in g])
    for i, g in enumerate(groups):
        for pool in ("correct", "other"):
            if pool in g and g[pool]["alive"][-1] and not g[pool]["exact"][-1]:
                print("No strict genotype at endpoint", ex.confirm.seeds(i)[0], pool,
                      g[pool]["alive"], g[pool]["exact"], g[pool]["breeders"][-1])

    def values(pool, metric):
        return np.stack([g[pool][metric] for g in eligible])

    for pool in eligible[0]:
        n, exact = values(pool, "alive"), values(pool, "exact")
        print(pool, "mean breeders", values(pool, "breeders")[:, -1].mean())
        print("survival", (n > 0).sum(axis=0), "any strict", (exact > 0).sum(axis=0))
        print("pooled exact", exact.sum(axis=0) / n.sum(axis=0))

    def alive(pool):
        return (values(pool, "alive")[:, -1] > 0).astype(int)

    effects = {
        "survival_correct_vs_other": alive("correct") - alive("other"),
        "breeders_correct_vs_other": (values("correct", "breeders") - values("other", "breeders"))[:, -1],
        "survival_correct_vs_any": alive("correct") - alive("any"),
    }
    for result in summarize(effects, seed=81917, draws=20000):
        print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("wiring_csv", type=Path)
    p.add_argument("output_csv", type=Path)
    p.add_argument("--score-only", action="store_true")
    p.add_argument("--jobs", type=int, default=2, choices=[1, 2])
    args = p.parse_args()
    data = ex.confirm.load(args.panel)
    genomes = ex.census(args.wiring_csv, data)
    if not args.score_only:
        run(args.output_csv, genomes, args.jobs)
    report(load(args.output_csv, genomes, data))
