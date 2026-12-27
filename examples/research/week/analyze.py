"""Verify committed W32 batches and summarize paired origins. Python stdlib only.

Run python3 examples/research/week/analyze.py ROOT, even on a paused campaign.
Only complete batches are read. Input data and campaign state are never modified.
"""
import argparse
from collections import Counter
from contextlib import closing, contextmanager
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sqlite3
from statistics import NormalDist
import tempfile
import zipfile

if __package__:
    from . import plan
else:
    import plan


CHUNK = re.compile(r"([0-9]{12})-([0-9]{6})-([a-f0-9]{64})\.csv")
ENV = ("duration", "gap", "fee", "prefix", "ticks")
ARMS = (
    "clock", "ordinary", "informed", "noise", "hunger", "neutral_marker",
    "informed_marker", "noise_marker", "intact", "erase", "invert", "test_noise",
    "noise_training", "bias_only", "scaffold", "scaffold_erase",
)
SIMPLE = (0, 1, 4, 13)
ENDPOINTS = ("breeders", "test_breeders", "survival")
# Control 17 is exploratory. Keep tests
# involving different evolutionary histories separate from within-history forks.
CONTRASTS = (
    *[(2, i, k) for i in (0, 1, 3, 4) for k in ("breeders", "survival")],
    *[(6, i, k) for i in (5, 7) for k in ("frequency", "retained", "survival")],
    *[(a, b, k) for a, b in ((8, 9), (8, 10), (8, 11), (14, 15))
      for k in ("test_breeders", "test_births", "survival")],
    *[(8, 16, k) for k in ENDPOINTS], (8, 17, "test_breeders"),
    *[(8, i, k) for i in (0, 1, 4, 12, 13, 14)
      for k in ("food_share", "breeders", "test_breeders", "survival")],
    *[(8, i, k) for i in (12, 14)
      for k in ("solver_share", "reverse_share", "joint_share", "excess_overlap")],
)
PANEL_CONTRASTS = CONTRASTS + (
    (8, 2, "test_breeders"),
    *[(8, 16, "late_" + k) for k in ENDPOINTS],
    *[(8, i, "late_test_breeders") for i in (9, 10, 11, 17, 2)],
)
Z95 = NormalDist().inv_cdf(0.975)


@dataclass
class Paired:
    n: int = 0
    mean: float = 0
    m2: float = 0
    wins: int = 0
    losses: int = 0

    def add(self, delta):
        self.n += 1
        self.wins += delta > 0
        self.losses += delta < 0
        old = self.mean
        self.mean += (delta - old) / self.n
        self.m2 += (delta - old) * (delta - self.mean)

    def limits(self, z):
        if self.n < 2 or self.m2 <= 0:
            return ("", "", "")
        se = math.sqrt(self.m2 / (self.n * (self.n - 1)))
        return se, self.mean - z * se, self.mean + z * se

    def direction(self, z):
        # Sparse differences and no observed variation do not establish equivalence.
        if self.n < 64 or self.wins + self.losses < 20 or self.m2 <= 0:
            return "sparse"
        _, lo, hi = self.limits(z)
        return "higher" if lo > 0 else "lower" if hi < 0 else "uncertain"


def outcomes(row, late=None):
    x = dict(zip(plan.HEADER[7:-3], map(int, row[7:-3])))
    alive = x["alive"]
    x.update(
        survival=int(alive > 0), train_survival=int(x["train_alive"] > 0),
        retained=int(x["copies"] > 0),
        frequency=x["copies"] / (2 * alive) if alive else 0,
        solver_share=x["positive"] / alive if alive else 0,
        reverse_share=x["negative"] / alive if alive else 0,
        food_share=x["food_switches"] / alive if alive else 0,
        joint_share=x["both"] / alive if alive else 0,
        # Keep the numerator integral so matching marginals give exact ties.
        excess_overlap=((x["both"] * alive - x["food_switches"] * x["positive"])
                        / (alive * alive) if alive else 0),
    )
    if late is not None:
        if (row[:9] != late[:9] or row[-3:-1] != late[-3:-1] or
                x["births"] - x["test_births"] != int(late[10]) - int(late[12])):
            raise ValueError("unmatched history across horizons")
        x.update(late_breeders=int(late[11]), late_test_breeders=int(late[13]),
                 late_survival=int(int(late[9]) > 0))
    return x


class Cell:
    def __init__(self, contrasts):
        self.n = 0
        self.sums = [Counter() for _ in range(len(ARMS) + 2)]
        self.effects = {c: Paired() for c in contrasts}
        # Index uses two bits for survival at the early endpoint, regardless of
        # marker retention. Keep every seed in the denominator of each term.
        self.survival_pairs = [0] * 4
        self.marker_delta = [0.0] * 4

    def add(self, scores):
        self.n += 1
        category = 2 * scores[6]["survival"] + scores[5]["survival"]
        self.survival_pairs[category] += 1
        self.marker_delta[category] += scores[6]["frequency"] - scores[5]["frequency"]
        for sums, metrics in zip(self.sums, scores):
            sums.update(metrics)
        for (a, b, key), effect in self.effects.items():
            effect.add(scores[a][key] - scores[b][key])


@contextmanager
def output_file(path):
    """Publish only complete files. Write the human-readable index last."""
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     newline="", suffix=".tmp", delete=False) as out:
        try:
            yield out
            out.flush()
            os.fsync(out.fileno())
            out.close()
            os.replace(out.name, path)
        finally:
            Path(out.name).unlink(missing_ok=True)


class Summary:
    def __init__(self):
        self.cells = {}
        self.blocks = 0
        self.panel = None

    def add(self, rows):
        """Accept single snapshots for pilots, paired snapshots for the GPU panel."""
        width = len(plan.HEADER)
        if (len(rows) != plan.BUNDLE or len(rows[0]) not in (width, 2 * width)
                or any(len(row) != len(rows[0]) for row in rows)):
            raise ValueError("incomplete seed block")
        panel = len(rows[0]) == 2 * width
        if self.panel is not None and panel != self.panel:
            raise ValueError("cannot mix single and paired horizons")
        if panel:
            late = [r[width:] for r in rows]
            rows = [r[:width] for r in rows]
        first = rows[0]
        if any(int(r[1]) != i or r[0] != first[0] or r[2:8] != first[2:8]
               or r[-3] != first[-3] for i, r in enumerate(rows)):
            raise ValueError("unpaired arm, environment or prefix")
        for group in (rows[8:12], rows[14:16]):
            if any(r[-2] != group[0][-2] or r[8] != group[0][8] for r in group):
                raise ValueError("unmatched history before test")
        scores = [outcomes(row, late[i] if panel else None) for i, row in enumerate(rows)]
        # Control 16 sees the outcome and may choose a different simple arm
        # at each horizon and for each quantity. Control 17 makes a single
        # training-only choice. Ties resolve to the first arm in SIMPLE.
        horizons = ("", "late_") if panel else ("",)
        pick = max(SIMPLE, key=lambda i: scores[i]["births"] - scores[i]["test_births"])
        scores.append({h + k: max(scores[i][h + k] for i in SIMPLE)
                       for h in horizons for k in ENDPOINTS})
        scores.append({h + "test_breeders": scores[pick][h + "test_breeders"] for h in horizons})
        self.panel = panel
        env = tuple(map(int, first[2:7]))
        if env not in self.cells:
            comparisons = PANEL_CONTRASTS if panel else CONTRASTS
            self.cells[env] = Cell(comparisons), Cell(comparisons)
        all_starts, reached = self.cells[env]
        all_starts.add(scores)
        if scores[0]["start_alive"] > 0:
            reached.add(scores)
        self.blocks += 1

    def write(self, root, source=""):
        if not self.blocks:
            raise ValueError("no complete seed blocks")
        root = Path(root)
        root.mkdir(exist_ok=True, parents=True)
        comparisons = PANEL_CONTRASTS if self.panel else CONTRASTS
        family = max(len(plan.ENVIRONMENTS), len(self.cells)) * len(comparisons) * 2
        adjusted = NormalDist().inv_cdf(1 - 0.025 / family)
        with output_file(root / "arms.csv") as f, output_file(root / "contrasts.csv") as g:
            arms, pairs = csv.writer(f), csv.writer(g)
            metrics = tuple(next(iter(self.cells.values()))[0].sums[0])
            arms.writerow((*ENV, "subset", "n", "arm", "policy", *metrics))
            pairs.writerow((*ENV, "subset", "n", "candidate", "control", "outcome",
                            "candidate_mean", "control_mean", "difference", "se", "lower95",
                            "upper95", "lower_family", "upper_family", "wins", "ties",
                            "losses", "direction"))
            for env, cells in sorted(self.cells.items()):
                for subset, cell in zip(("all", "reached_switch"), cells):
                    n = cell.n
                    if not n:
                        continue
                    for i, sums in enumerate(cell.sums[:len(ARMS)]):
                        arms.writerow((*env, subset, n, i, ARMS[i], *(sums[k] / n for k in metrics)))
                    for (a, b, k), p in cell.effects.items():
                        pairs.writerow((*env, subset, n, a, b, k, cell.sums[a][k] / n,
                                        cell.sums[b][k] / n, p.mean, *p.limits(Z95),
                                        *p.limits(adjusted)[1:], p.wins, n - p.wins - p.losses,
                                        p.losses, p.direction(adjusted)))
        with output_file(root / "marker_survival.csv") as f:
            writer = csv.writer(f)
            writer.writerow((*ENV, "subset", "n", "both_alive", "informed_only_alive",
                             "neutral_only_alive", "neither_alive", "both_contribution",
                             "informed_only_contribution", "neutral_only_contribution",
                             "asymmetric_contribution", "total_difference"))
            for env, cells in sorted(self.cells.items()):
                for subset, cell in zip(("all", "reached_switch"), cells):
                    if cell.n:
                        _, neutral, informed, both = (d / cell.n for d in cell.marker_delta)
                        writer.writerow((*env, subset, cell.n, *reversed(cell.survival_pairs),
                                         both, informed, neutral, informed + neutral,
                                         cell.effects[6, 5, "frequency"].mean))
        report = self._report(family, adjusted, source)
        with output_file(root / "report.md") as f:
            f.write(report)
        return report

    def _report(self, family, adjusted, source):
        reached = sum(pair[1].n for pair in self.cells.values())
        lines = [
            "# W32 gathering study",
            "",
            f"Analyzed {self.blocks * plan.BUNDLE:,} worlds from {self.blocks:,} paired seed "
            f"blocks in {len(self.cells)} settings. {reached:,} blocks reached the switch "
            "with living agents. All starts count in the following tables. "
            "If seeds repeat across settings, each setting is analyzed separately.",
            "",
            "A setting lists risk duration in ticks, the probability of losing access on safe "
            "ticks per thousand, and the interval in ticks between one-unit upkeep charges. "
            "Zero disables upkeep. The last two numbers are the prefix and study lengths. "
            "An arrow marks a change in safe access at the final quarter. In the raw CSV, "
            "gap codes 1001 through 2000 mean gap minus 1000 during training, then 850 per "
            "thousand during the test. For instance, 1400 means 400 → 850.",
            "",
            "Each number is a mean paired difference. A plus or minus sign gives the direction. "
            "A star means the family-adjusted interval excludes zero and the comparison "
            "meets the minimum sample checks. A question mark flags sparse data or no variation.",
        ]
        if self.panel:
            times = sorted({env[4] - env[4] * 3 // 4 for env in self.cells})
            exposure = ", ".join(f"{t:,} and {4 * t:,}" for t in times)
            lines += [
                "",
                f"Early and late observations follow the same worlds for {exposure} test ticks "
                "after one transfer. The study length shown in the setting ends at the early "
                "observation. The late observation includes the early test. All unqualified "
                "outcomes are early. In the CSVs, late outcomes carry the prefix `late_`.",
            ]
        lines += ["", "## Screening results across settings", "",
                  "| Outcome and controls | Higher | Lower | Uncertain | Sparse |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for title, comparison in (
            ("Breeding children, informed versus clock", (2, 0, "breeders")),
            ("Modifier frequency, informed versus neutral", (6, 5, "frequency")),
            ("Solver share, real versus unrelated cues", (8, 12, "solver_share")),
            ("Test breeding children, intact versus erased", (8, 9, "test_breeders")),
            ("Test breeding children, intact versus best simple per seed", (8, 16, "test_breeders")),
            ("Test breeding children, intact versus training pick", (8, 17, "test_breeders")),
            ("Test breeding children, scaffold versus erased", (14, 15, "test_breeders")),
            ("Late test breeding children, intact versus erased", (8, 9, "late_test_breeders")),
            ("Late test breeding children, intact versus best simple per seed",
             (8, 16, "late_test_breeders")),
            ("Late test breeding children, intact versus training pick", (8, 17, "late_test_breeders")),
        ):
            if not self.panel and comparison[2].startswith("late_"):
                continue
            counts = Counter(pair[0].effects[comparison].direction(adjusted)
                             for pair in self.cells.values())
            lines.append(f"| {title} | {counts['higher']} | {counts['lower']} | "
                         f"{counts['uncertain']} | {counts['sparse']} |")
        if source:
            lines += ["", f"Input snapshot `{source}`."]
        for title, note, columns in (
            ("Does the supplied rule help?",
             "The informed rule can lift the veto on a risky gather after a good warning. "
             "Measure its effect on study-born children that later reproduced. Compare it to "
             "timing alone, ordinary action, random warnings and hunger. "
             "For invasion, compare final modifier frequency and retention to the neutral "
             "marker in clock residents. Share differences use percentage points.",
             [("Clock", 2, 0, "breeders"), ("Ordinary", 2, 1, "breeders"),
              ("Noise", 2, 3, "breeders"), ("Hunger", 2, 4, "breeders"),
              ("Frequency", 6, 5, "frequency"), ("Retention", 6, 5, "retained")]),
            ("Does evolution make use of the warning?",
             "The first four differences count test-born children that reproduced in the "
             "final quarter. Compare intact readout with erasure, sign inversion and new "
             "independent cues after identical training. The scaffold column compares "
             "intact and erased readout after starting with input and retention enabled. "
             "The last two columns compare training on real versus unrelated cues. "
             "They show terminal solver and food-response shares in percentage points.",
             [("Erase", 8, 9, "test_breeders"), ("Invert", 8, 10, "test_breeders"),
              ("New cues", 8, 11, "test_breeders"), ("Scaffold", 14, 15, "test_breeders"),
              ("Solver", 8, 12, "solver_share"), ("Food", 8, 12, "food_share")]),
            ("Can the evolved rule beat simple alternatives?",
             "Compare test breeding children of intact evolution with each simpler policy. "
             "Best takes the largest of the four simple counts separately in each seed. "
             "This retrospective comparison is control 16 in contrasts.csv. "
             "Training pick is exploratory control 17. Within each seed, choose the simple "
             "arm with the most births before the test, breaking ties in order 0, 1, 4, 13. "
             "Evaluate its breeding children in the test. Neither comparison adds worlds.",
             [("Clock", 8, 0, "test_breeders"), ("Ordinary", 8, 1, "test_breeders"),
              ("Hunger", 8, 4, "test_breeders"), ("Bias", 8, 13, "test_breeders"),
              ("Best", 8, 16, "test_breeders"), ("Training pick", 8, 17, "test_breeders")]),
            ("Is there a crossover against the best simple alternative?",
             "Compare intact evolution with control 16. For each seed take the best simple "
             "arm separately for each outcome and horizon. Cumulative counts study-born "
             "children that reproduced by that observation. Test counts only children born "
             "after transfer that reproduced by then. Survival is the percentage point "
             "difference in worlds with living agents. Look for an early deficit and late "
             "advantage in the same outcome, each marked with a star. A sign change alone "
             "is weak evidence. The two observations share a history.",
             [("Early cumulative", 8, 16, "breeders"), ("Late cumulative", 8, 16, "late_breeders"),
              ("Early test", 8, 16, "test_breeders"), ("Late test", 8, 16, "late_test_breeders"),
              ("Early survival", 8, 16, "survival"), ("Late survival", 8, 16, "late_survival")]),
            ("Does the readout still help in the longer test?",
             "Compare late test breeding children of intact evolution with three changes "
             "after identical training. Then compare with the same training pick as before "
             "and the supplied informed rule. The last two controls have separate histories.",
             [("Erase", 8, 9, "late_test_breeders"), ("Invert", 8, 10, "late_test_breeders"),
              ("New cues", 8, 11, "late_test_breeders"),
              ("Training pick", 8, 17, "late_test_breeders"), ("Informed", 8, 2, "late_test_breeders")]),
            ("Do the two responses occur together?",
             "Compare real and unrelated training cues. Joint is the difference in shares "
             "passing both probes in the same agent. Excess subtracts each world's product "
             "of the marginal shares before comparison. Use this as a descriptive check. "
             "Food response means rest at food 0 and gather at 64. Solver means correct "
             "classification for both signs at every delay from 2 through 5. All columns "
             "use percentage points.",
             [("Joint", 8, 12, "joint_share"), ("Excess", 8, 12, "excess_overlap"),
              ("Reversed", 8, 12, "reverse_share"), ("Survival", 8, 12, "survival")]),
        ):
            if not self.panel and any(col[3].startswith("late_") for col in columns):
                continue
            lines += ["", "## " + title, "", note, "",
                      "| Setting | Seeds | " + " | ".join(x[0] for x in columns) + " |",
                      "| --- | ---: |" + " ---: |" * len(columns)]
            for env, (cell, _) in sorted(self.cells.items()):
                duration, gap, fee, prefix, ticks = env
                access = f"{gap - 1000} → 850" if gap > 1000 else str(gap)
                fields = [f"{duration} / {access} / {fee} / {prefix} / {ticks}", str(cell.n)]
                for _, a, b, k in columns:
                    effect = cell.effects[a, b, k]
                    scale = 1 if k.endswith("breeders") else 100
                    mark = {"higher": "★", "lower": "★", "sparse": "?"}.get(
                        effect.direction(adjusted), ""
                    )
                    fields.append(f"{effect.mean * scale:+.3f}" + mark)
                lines.append("| " + " | ".join(fields) + " |")
        lines += [
            "", "## Interpretation", "",
            "Beating unrelated warnings alone can reflect the cost of bad information. "
            "Compare the strongest simple controls, then check whether an informed marker "
            "spreads more than a neutral one. A positive readout effect after training is "
            "stronger evidence of use than a solver count alone. Passing both terminal probes "
            "does not establish that the individual used both skills to reproduce. The "
            "study supplies a memory cell and a common safety veto.",
            "",
            "Use `marker_survival.csv` to separate marker spread from world survival. "
            "A world is alive if any agent survives, even if it lost the marker. In each pair "
            "compare final frequency with the informed marker (arm 6) minus neutral (arm 5). "
            "The contribution where both worlds survive plus the contribution where only "
            "one survives equals the overall difference. Both terms use the full row count "
            "as denominator. Pairs where both worlds died contribute zero. This decomposition "
            "alone cannot establish a direct advantage inside a surviving population.",
            "",
            "`arms.csv` contains per-world means. In `contrasts.csv` the candidate and control "
            "are arm numbers except for derived controls 16 and 17. The effect is candidate minus control. Shares are fractions "
            "in both files. Final shares count extinctions as zero. Frequency counts living "
            "marker copies divided by twice the final population. Retention is the fraction "
            "of starts in the row with any marker left. Markers apply "
            "only to arms 5 through 7. The solver probe "
            "applies only to arms 8 through 15 except bias-only. The reached_switch "
            "subset excludes only starts already extinct before the study.",
            "",
            f"Intervals use the paired standard error across seeds, normal 95% limits and "
            f"two-sided Bonferroni limits over {family:,} comparisons including "
            "both subsets. Blank limits indicate fewer than two observations or no variation. "
            "Use the per-arm train_survival and survival columns to check for extinction "
            "before the readout intervention and at the first endpoint, respectively. "
            "The direction screen requires at least 64 pairs and 20 non-ties. "
            "These are descriptive screens. Repeated looks and data-dependent stopping "
            "are outside the adjustment. A partial run needs independent confirmation.",
        ]
        return "\n".join(lines) + "\n"


def chunks(root):
    """Sort the filename snapshot on disk so RAM does not grow with the number of shards."""
    directory = root / "chunks"
    with closing(sqlite3.connect("")) as db:
        db.execute("CREATE TABLE files (name TEXT PRIMARY KEY) WITHOUT ROWID")
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.name.endswith((".tmp", ".part")):
                    continue
                if not entry.is_file(follow_symlinks=False) or not CHUNK.fullmatch(entry.name):
                    raise ValueError(f"unrecognized batch {entry.name}")
                db.execute("INSERT INTO files VALUES (?)", (entry.name,))
        start = 0
        for (name,) in db.execute("SELECT name FROM files ORDER BY name"):
            match = CHUNK.fullmatch(name)
            count = int(match[2])
            if int(match[1]) != start:
                raise ValueError(f"gap or duplicate batch at {start}")
            if not (0 < count <= 8192 and count % plan.BUNDLE == 0 and start + count <= plan.TOTAL):
                raise ValueError(f"invalid batch size at {start}")
            path = directory / name
            if path.stat().st_size > (count + 1) * 16384:
                raise ValueError(f"oversized batch at {start}")
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != match[3]:
                raise ValueError(f"batch digest mismatch at {start}")
            if not raw.endswith(b"\n") or b"\r" in raw or raw.count(b"\n") != count + 1:
                raise ValueError(f"unexpected batch length or line terminator at {start}")
            table = csv.reader(io.StringIO(raw.decode("ascii")), strict=True)
            if tuple(next(table)) != tuple(plan.PANEL_HEADER):
                raise ValueError(f"schema mismatch at {start}")
            rows = list(table)
            if len(rows) != count or any(len(row) != len(plan.PANEL_HEADER) for row in rows):
                raise ValueError(f"missing or incomplete world at {start}")
            plan.validate_panel(plan.batch(start, count), rows)
            yield name, rows
            start += count


def analyze(root):
    root = Path(root)
    status = root / "status.json"
    reported = json.loads(status.read_text()).get("cases", 0) if status.exists() else 0
    summary = Summary()
    snapshot = hashlib.sha256()
    for name, rows in chunks(root):
        snapshot.update((name + "\n").encode("ascii"))
        for i in range(0, len(rows), plan.BUNDLE):
            summary.add(rows[i:i + plan.BUNDLE])
    if summary.blocks * plan.BUNDLE < reported:
        raise ValueError("the last recorded batch is missing")
    report = summary.write(root, snapshot.hexdigest())
    export_summary(root, snapshot.hexdigest(), summary.blocks)
    return report


def export_summary(root, snapshot, blocks):
    """Create a small review packet without machine paths, UUIDs or raw world rows."""
    def read(name):
        p = root / name
        return json.loads(p.read_text()) if p.is_file() else {}

    def numbers(record, keys):
        return {k: record[k] for k in keys if type(record.get(k)) in (int, float)}

    def hashes(items, pattern):
        return {k: v for k, v in items.items() if re.fullmatch(pattern, k)
                and isinstance(v, str) and re.fullmatch(r"[a-f0-9]{64}", v)}

    state, manifest = read("status.json"), read("manifest.json")
    commit = manifest.get("commit")
    meta = {"worlds": blocks * plan.BUNDLE, "blocks": blocks, "snapshot": snapshot,
            "commit": commit if re.fullmatch(r"[a-f0-9]{40,64}", str(commit)) else None,
            "source": hashes(manifest.get("source", {}),
                             r"(?:examples/research|engine/perf)/(?:[\w-]+/)*[\w-]+\.\w+")}
    meta.update(numbers(state, ("seconds", "width", "k", "case_rate", "sampled_peak_temperature_c",
                                "sampled_peak_gpu_percent", "sampled_peak_device_used_mib")))
    gpu = state.get("gpu", {})
    meta["device"] = {k: gpu[k] for k in ("name", "memory.total", "compute_cap", "driver_version")
                      if k in gpu and re.fullmatch(r"[\w .,+()-]+", str(gpu[k]))}
    meta["launches"] = []
    for path in sorted(root.glob("launch-*.json")):
        record = read(path.name)
        # Never copy full launch records or open-ended nested metadata. These
        # can contain command paths, device IDs and local operator settings.
        launch = numbers(record, ("start", "width", "k"))
        launch["settings"] = numbers(record.get("settings", {}), (
            "hours", "max_width", "max_cases", "free_vram_mib", "cooldown_c", "resume_c", "abort_c"
        ))
        launch["binaries"] = hashes(record.get("binaries", {}), r"reference|runner")
        launch["tuning"] = [numbers(t, ("width", "k", "seconds", "ticks", "cases_per_second"))
                            for t in record.get("tuning", [])]
        meta["launches"].append(launch)
    with tempfile.NamedTemporaryFile(dir=root, suffix=".part", delete=False) as out:
        try:
            with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
                for name in ("report.md", "arms.csv", "contrasts.csv", "marker_survival.csv"):
                    z.write(root / name, name)
                z.writestr("run.json", json.dumps(meta, indent=2, allow_nan=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
            out.close()
            os.replace(out.name, root / "week_summary.zip")
        finally:
            Path(out.name).unlink(missing_ok=True)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(analyze(args.root).splitlines()[2])
    print(f"Results in {args.root / 'report.md'}")
