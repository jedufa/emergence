"""Read-only W32 follow-up on matched reversals and breeding in the extension."""
import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path

if __package__:
    from . import analyze, plan, snapshot
else:
    import analyze
    import plan
    import snapshot

SIGNS = ("loss", "tie", "win")
PAIRS = tuple(f"{a}_{b}" for a in SIGNS for b in SIGNS)
CONTROLS = (0, 1, 4, 13, 16, 17, 2, 9, 10, 11)
COUNTS = ("candidate_low", "candidate_high", "control_low", "control_high",
          "difference_low", "difference_high",
          "certain_wins", "certain_ties", "certain_losses", "unresolved")
INDEX = {name: plan.PANEL_HEADER.index(name) for name in (
    "alive", "births", "breeders", "test_births", "test_breeders",
    "late_alive", "late_breeders", "late_test_births", "late_test_breeders")}


def breeder_bounds(x):
    """Bound distinct individuals born AND first breeding after the early snapshot."""
    births = x["late_test_births"] - x["test_births"]
    new = x["late_test_breeders"] - x["test_breeders"]
    # The remaining new parents counted since the switch were born in training.
    training = x["late_breeders"] - x["breeders"] - new
    unbred = x["test_births"] - x["test_breeders"]
    unbred_training = x["births"] - x["test_births"] - (x["breeders"] - x["test_breeders"])
    if (births < 0 or new < 0 or unbred < 0 or
            not 0 <= training <= min(x["alive"], unbred_training) or
            new + training > 2 * births or (births and x["alive"] < 2)):
        raise ValueError("impossible extension parent counts")
    # Earlier children can contribute at most once and must be alive at the
    # boundary. At least the final newborn has no subsequent birth to parent.
    low = max(0, new - min(unbred, x["alive"] - training))
    high = min(new, max(0, births - 1))
    if low > high:
        raise ValueError("inconsistent extension cohort bounds")
    return low, high


def sign(difference):
    return SIGNS[(difference > 0) - (difference < 0) + 1]


class Setting:
    def __init__(self):
        self.cross = {outcome: Counter() for outcome in analyze.ENDPOINTS}
        self.totals = {arm: Counter() for arm in CONTROLS}

    def add(self, rows):
        scores = [{k: int(row[i]) for k, i in INDEX.items()} for row in rows]
        for x in scores:
            x["survival"] = int(x["alive"] > 0)
            x["late_survival"] = int(x["late_alive"] > 0)
        for outcome, counts in self.cross.items():
            def relative(key):
                return sign(scores[8][key] - max(scores[i][key] for i in analyze.SIMPLE))

            counts[f"{relative(outcome)}_{relative('late_' + outcome)}"] += 1

        # Control 16 maximizes the extension-born endpoint itself, separately
        # inside each origin. Subtracting two retrospective maxima is invalid.
        bounds = [breeder_bounds(x) for x in scores]
        best = tuple(max(bounds[i][end] for i in analyze.SIMPLE) for end in (0, 1))
        pick = max(analyze.SIMPLE, key=lambda i: scores[i]["births"] - scores[i]["test_births"])
        bounds.extend((best, bounds[pick]))
        a, b = bounds[8]
        for arm, totals in self.totals.items():
            c, d = bounds[arm]
            lo, hi = a - d, b - c
            totals["candidate_low"] += a
            totals["candidate_high"] += b
            totals["control_low"] += c
            totals["control_high"] += d
            totals["difference_low"] += lo
            totals["difference_high"] += hi
            result = ("certain_wins" if lo > 0 else "certain_losses" if hi < 0
                      else "certain_ties" if lo == hi == 0 else "unresolved")
            totals[result] += 1

    def verify(self, cell):
        for outcome, counts in self.cross.items():
            for j, prefix in enumerate(("", "late_")):
                effect = cell.effects[8, 16, prefix + outcome]
                margins = Counter()
                for pair, count in counts.items():
                    margins[pair.split("_")[j]] += count
                if (sum(margins.values()) != cell.n or margins["win"] != effect.wins or
                        margins["loss"] != effect.losses):
                    raise ValueError("reversal counts differ from the pinned reducer")
        for totals in self.totals.values():
            if sum(totals[key] for key in COUNTS[-4:]) != cell.n:
                raise ValueError("incomplete extension bounds")


def read(root, cycles):
    # The pinned reducer retains marginal wins, ties and losses only. Re-read
    # the individual pairs and require exactly the same selected CSV rows.
    summary, digest = snapshot.read_prefix(root, cycles)
    settings = {env: Setting() for env in summary.cells}
    remaining = cycles * snapshot.CYCLE
    check = hashlib.sha256()
    for _, rows in analyze.chunks(root):
        selected = rows[:remaining]
        check.update("".join(",".join(row) + "\n" for row in selected).encode("ascii"))
        for i in range(0, len(selected), plan.BUNDLE):
            env = tuple(map(int, selected[i][2:7]))
            settings[env].add(selected[i:i + plan.BUNDLE])
        remaining -= len(selected)
        if not remaining:
            break
    if remaining or check.hexdigest() != digest:
        raise ValueError("campaign prefix changed between reads")
    for env, setting in settings.items():
        setting.verify(summary.cells[env][0])
    return settings, digest


def extension(root, output, cycles):
    root, output = (Path(p).expanduser().resolve() for p in (root, output))
    cache = (Path.home() / ".cache/emergence/w32-week").resolve()
    if output.is_relative_to(root) or output.is_relative_to(cache):
        raise ValueError("choose a new output directory outside the campaign and launcher cache")
    if output.exists():
        raise ValueError(f"output already exists at {output}")
    settings, digest = read(root, cycles)
    output.mkdir(mode=0o700, parents=True)
    with analyze.output_file(output / "crossovers.csv") as f, analyze.output_file(output / "bounds.csv") as g:
        crosses, bounds = csv.writer(f), csv.writer(g)
        header = (*analyze.ENV, "n", "candidate", "control")
        crosses.writerow((*header, "outcome", *PAIRS))
        bounds.writerow((*header, *COUNTS))
        for env, setting in sorted(settings.items()):
            for outcome, counts in setting.cross.items():
                crosses.writerow((*env, cycles, 8, 16, outcome, *(counts[k] for k in PAIRS)))
            for arm, totals in setting.totals.items():
                bounds.writerow((*env, cycles, 8, arm, *(totals[k] for k in COUNTS)))
    scope = (
        f"Campaign {snapshot.PIN}\nFirst {cycles:,} complete cycles. CSV rows SHA-256 {digest}\n"
        f"{cycles * snapshot.CYCLE:,} worlds. All starts, {cycles:,} origins per setting.\n"
        "Crossovers give early then late signs for the same origins. Bounds are integer totals "
        "for children born and breeding in the additional 4,500 ticks. Divide by n for means.\n"
        "These are descriptive accounting bounds, not confidence intervals. See EXTENSION.md.\n"
    )
    with analyze.output_file(output / "scope.txt") as f:
        f.write(scope)
    return scope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=snapshot.DEFAULT_ROOT)
    parser.add_argument("--cycles", type=int, required=True, help="complete cycles from world zero")
    parser.add_argument("--output", type=Path, help="new directory, default ~/w32-extension-CYCLES")
    args = parser.parse_args()
    output = args.output or Path.home() / f"w32-extension-{args.cycles}"
    try:
        print(extension(args.root, output, args.cycles), end="")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Extension stopped. {error}\n")
    print(f"Results in {output.expanduser().resolve()}")


if __name__ == "__main__":
    main()
