"""Run, validate and summarize paired W32 gather and rare-modifier experiments."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd

FIXED = ("ordinary", "clock", "independent", "reversed", "informed", "skip")
MIXED = ("skip", "informed", "independent", "reversed", "ordinary")
WINDOWS = ("informed", "independent", "skip", "clock", "ordinary", "cautious", "cautious_noise")
FRONTIERS = (0, 100, 500, 1000, 2500)
HEADERS = {
    "fixed": "seed,arm,initial_alive,ticks,decisions,exposed,matched,vetoes,good_attempts,"
             "bad_attempts,births,breeding_children,alive",
    "mixed": "seed,arm,tick,initial_alive,initial_copies,alive,copies,carriers,births,"
             "inherited,overrides",
}
HEADERS["challenge"] = HEADERS["mixed"]
HEADERS["windows"] = "duration," + HEADERS["fixed"]


def run(root, jobs):
    root.mkdir(exist_ok=False, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "probe"
        source = Path(__file__).with_name("patch_memory.cpp")
        subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing", source,
                        "-o", exe], check=True)
        for group, n in [("fixed", 64), ("mixed", 128), ("windows", 64), ("challenge", 128)]:
            extra = {"fixed": [], "mixed": ["invasion"], "windows": ["windows"],
                     "challenge": ["challenge"]}[group]

            def one(i):
                return subprocess.check_output([exe, str(i), *extra], text=True)

            with ThreadPoolExecutor(jobs) as pool:
                rows = "".join(pool.map(one, range(n)))
            (root / f"{group}.csv").write_text(HEADERS[group] + "\n" + rows)


def verified(root, group):
    data = pd.read_csv(root / f"{group}.csv")
    assert list(data.columns) == HEADERS[group].split(",")
    assert data.notna().all().all()
    for col in data.drop(columns=["arm"]):
        assert pd.api.types.is_integer_dtype(data[col]) and data[col].ge(0).all()
    assert data.alive.le(512).all() and data.initial_alive.le(512).all()
    assert data.groupby("seed").initial_alive.nunique().eq(1).all()
    assert data.loc[data.initial_alive.eq(0), ["births", "alive"]].eq(0).all().all()
    if group in ("fixed", "windows"):
        if group == "fixed":
            axes = [[50000017 + 1013*i for i in range(64)], FIXED]
            names = ["seed", "arm"]
        else:
            axes = [[1, 4, 8], [73000019 + 1021*i for i in range(64)], WINDOWS]
            names = ["duration", "seed", "arm"]
        assert data.ticks.le(2500).all() and (data.alive.eq(0) | data.ticks.eq(2500)).all()
        assert data.matched.le(data.exposed).all() and data.exposed.le(data.decisions).all()
        assert (data.good_attempts + data.bad_attempts + data.vetoes <= data.exposed).all()
        assert data.breeding_children.le(data.births).all()
        assert data.loc[data.arm.eq("clock"), ["bad_attempts", "good_attempts"]].eq(0).all().all()
        assert data.loc[data.arm.eq("cautious"), "bad_attempts"].eq(0).all()
        assert data.loc[data.arm.eq("ordinary"), "vetoes"].eq(0).all()
    else:
        if group == "mixed":
            axes = [[61000021 + 1031*i for i in range(128)], MIXED, FRONTIERS]
        else:
            axes = [[87000023 + 1049*i for i in range(128)],
                    ("clock", "cautious", "cautious_noise"), FRONTIERS]
        names = ["seed", "arm", "tick"]
        assert data.initial_copies.eq((data.initial_alive + 15) // 16).all()
        start = data[data.tick.eq(0)]
        assert start.copies.eq(start.initial_copies).all() and start.alive.eq(start.initial_alive).all()
        assert data.carriers.le(data.alive).all()
        assert data.copies.between(data.carriers, 2 * data.carriers).all()
        assert data.copies.le(data.initial_copies + data.inherited).all()
        assert data.inherited.le(2 * data.births).all()
        assert data.loc[data.arm.isin(["skip", "clock"]), "overrides"].eq(0).all()
        trajectories = data.sort_values("tick").groupby(["seed", "arm"])
        assert trajectories[["births", "inherited", "overrides"]].diff().dropna().ge(0).all().all()
        # With no mutation of the marker it cannot reappear after loss.
        assert (trajectories.copies.cummin().gt(0) | data.sort_values("tick").copies.eq(0)).all()
        data["frequency"] = (data.copies / (2 * data.alive)).fillna(0)
        data["retained"] = data.copies.gt(0).astype(int)
    expected = pd.MultiIndex.from_product(axes, names=names)
    assert data.set_index(names).index.sort_values().equals(expected.sort_values())
    data["survival"] = data.alive.gt(0).astype(int)
    return data


def summarize(root):
    records = []
    for group in HEADERS:
        data = verified(root, group)
        cells = ([(2500, d) for d in (1, 4, 8)] if group == "windows"
                 else [(2500, 1)] if group == "fixed" else [(t, 8 if group == "challenge" else 1) for t in FRONTIERS])
        outcomes = (["births", "breeding_children", "alive", "survival"] if group in ("fixed", "windows")
                    else ["frequency", "retained", "births", "alive", "survival"])
        for t, duration in cells:
            table = data
            if group in ("mixed", "challenge"):
                table = data[data.tick.eq(t)]
            if group == "windows":
                table = data[data.duration.eq(duration)]
            active = sorted(table.loc[table.initial_alive.gt(0), "seed"].unique())
            for subset in ["all", "reached_switch"]:
                part = table if subset == "all" else table[table.seed.isin(active)]
                n = part.seed.nunique()
                if not n:
                    continue
                draws = np.random.default_rng(88888).integers(n, size=(20000, n))
                for outcome in outcomes:
                    scores = part.pivot(index="seed", columns="arm", values=outcome).sort_index()
                    candidates = ["informed", "cautious"] if group == "windows" else ["informed"]
                    if group == "challenge":
                        candidates = ["cautious"]
                    for candidate in candidates:
                        for control in scores.columns.drop(candidate):
                            diff = (scores[candidate] - scores[control]).to_numpy()
                            low, high = np.quantile(diff[draws].mean(axis=1), [.025, .975])
                            records.append((group, t, duration, subset, n, outcome, candidate, control,
                                            scores[candidate].mean(), scores[control].mean(),
                                            diff.mean(), low, high, sum(diff > 0),
                                            sum(diff == 0), sum(diff < 0)))
    return pd.DataFrame(records, columns="group tick duration subset n outcome candidate control treated baseline "
                        "difference lower upper wins ties losses".split())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for data validation")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if not args.score_only:
        run(args.directory, args.jobs)
    print(summarize(args.directory).to_csv(index=False, float_format="%.9g"), end="")
