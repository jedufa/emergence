"""Read a fixed, balanced prefix of a live W32 week campaign. No GPU required."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import NormalDist
import zipfile

if __package__:
    from . import analyze, plan
else:
    import analyze
    import plan

DEFAULT_ROOT = Path.home() / ".local/share/emergence/w32-week"
PIN = "05e90fb463a9a46e5744a1013913901f2bf09cc1"
CYCLE = plan.BUNDLE * len(plan.ENVIRONMENTS)


def check_run(root, target):
    manifest = json.loads((root / "manifest.json").read_text())
    if (not isinstance(manifest, dict) or not isinstance(manifest.get("source"), dict)
            or manifest.get("commit") != PIN or manifest.get("schema") != list(plan.PANEL_HEADER)
            or manifest.get("bundle") != plan.BUNDLE or manifest.get("total") != plan.TOTAL):
        raise ValueError(f"expected the W32 two-horizon campaign at {PIN}")
    # Never import code from the run directory or require the original GPU host.
    for module in (plan, analyze):
        path = Path(module.__file__)
        expected = manifest["source"].get(f"examples/research/week/{path.name}")
        if expected != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"{path.name} differs from the campaign manifest")
    status = json.loads((root / "status.json").read_text())
    count = status.get("cases") if isinstance(status, dict) else None
    if type(count) is not int or not 0 <= count <= plan.TOTAL or count % plan.BUNDLE:
        raise ValueError("invalid committed case count")
    if status.get("state") == "failed":
        raise ValueError("campaign reported a failure. Check campaign.log before interpretation")
    if count < target:
        raise ValueError(f"need {target:,} committed worlds, have {count:,}. No partial snapshot")


def read_prefix(root, cycles):
    target = cycles * CYCLE
    if not 0 < target <= plan.TOTAL:
        raise ValueError(f"cycles must be in 1..{plan.TOTAL // CYCLE}")
    check_run(root, target)
    summary = analyze.Summary()
    fingerprint = hashlib.sha256()
    remaining = target
    # The existing reader verifies the digest, schedule, paired histories and
    # both horizons of every touched chunk, including a split boundary chunk.
    for _, rows in analyze.chunks(root):
        selected = rows[:remaining]
        for i in range(0, len(selected), plan.BUNDLE):
            summary.add(selected[i:i + plan.BUNDLE])
        # Hash only the consumed CSV rows. The batch width is irrelevant.
        fingerprint.update("".join(",".join(row) + "\n" for row in selected).encode("ascii"))
        remaining -= len(selected)
        if not remaining:
            break
    if (remaining or len(summary.cells) != len(plan.ENVIRONMENTS)
            or any(cell.n != cycles for cell, _ in summary.cells.values())):
        raise ValueError("missing or unbalanced committed prefix")
    return summary, fingerprint.hexdigest()


def snapshot(root, output, cycles):
    root, output = (Path(p).expanduser().resolve() for p in (root, output))
    cache = (Path.home() / ".cache/emergence/w32-week").resolve()
    if output.is_relative_to(root) or output.is_relative_to(cache):
        raise ValueError("choose a new output directory outside the campaign and launcher cache")
    if output.exists():
        raise ValueError(f"output already exists at {output}")
    summary, digest = read_prefix(root, cycles)
    cells = [cell for cell, _ in summary.cells.values()]
    n = len(cells)
    trained = sum(cell.sums[8]["train_survival"] for cell in cells)
    # Use the same adjusted directions as the published report. The joint
    # count below is descriptive and has no separate significance test.
    family = n * len(analyze.PANEL_CONTRASTS) * 2
    z = NormalDist().inv_cdf(1 - 0.025 / family)
    crossed = helped = joint = 0
    for cell in cells:
        early = cell.effects[8, 16, "breeders"].direction(z)
        late = cell.effects[8, 16, "late_breeders"].direction(z)
        crossover = early == "lower" and late == "higher"
        useful = all(cell.effects[8, arm, "late_test_breeders"].direction(z) == "higher"
                     for arm in (9, 10, 11))
        crossed += crossover
        helped += useful
        joint += crossover and useful

    worlds = summary.blocks * plan.BUNDLE
    scope = (
        f"{worlds:,} worlds from the start, {summary.blocks:,} paired origins, "
        f"{cycles:,} origins per setting.\n"
        f"Intact populations alive at the test boundary in {trained:,}/{summary.blocks:,} origins.\n"
        f"Cumulative crossover vs best simple in {crossed}/{n} settings. "
        f"Late test advantage vs all three readout controls in {helped}/{n}. "
        f"Both in {joint}/{n}.\n"
        "All starts count. Sparse or uncertain results do not establish absence.\n"
        "Exploratory only. Repeated looks are outside the adjustment. "
        "Keep the compute budget independent of results."
    )
    output.mkdir(mode=0o700, parents=True)
    summary.write(output, digest)
    (output / "scope.txt").write_text(
        f"Campaign {PIN}\nFirst {cycles:,} complete cycles. CSV rows SHA-256 {digest}\n"
        f"{scope}\n", encoding="utf-8")
    # Keep the interim packet distinct from the final campaign archive.
    with zipfile.ZipFile(output / "snapshot.zip", "x", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in ("scope.txt", "report.md", "arms.csv", "contrasts.csv", "marker_survival.csv"):
            zf.write(output / name, name)
    return scope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="campaign result directory")
    parser.add_argument("--cycles", type=int, required=True,
                        help=f"origins per setting, each cycle uses {CYCLE:,} worlds")
    parser.add_argument("--output", type=Path, help="new directory, default ~/w32-read-CYCLES")
    args = parser.parse_args()
    output = args.output or Path.home() / f"w32-read-{args.cycles}"
    try:
        print(snapshot(args.root, output, args.cycles))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Snapshot stopped. {error}\n")
    print(output.expanduser().resolve() / "snapshot.zip")


if __name__ == "__main__":
    main()
