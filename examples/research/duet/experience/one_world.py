"""Replay and verify one selected 72,000-tick world with no imported state."""
import argparse
import hashlib
from pathlib import Path
import sys
import tempfile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from examples.research.duet.experience.unforced import study as u

EXPECTED = "c64f6804712b0eb329733836b2c50698c84ff6ced4bdeb157315bbec2124cb2e"


def verify(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("the 28 measured windows differ from the selected reference")
    (_, rows), = u.decode(path, [u.CASE], solo=True)
    return rows


def show(rows):
    summary = rows["free", "hard", 4]
    print("Selected example from the original 64 random-policy trials.")
    print("The 63 failures are retained in the founder comparison.")
    print("This CPU experiment restores native random policy draws and permits")
    print("growth from one blank unit to six. It keeps the high founder reserves.")
    for name, label in [
        ("first_birth", "First birth"), ("first_wide", "First child with a wider circuit"),
        ("first_descendant", "First birth with a nonfounder parent"),
        ("first_deep", "First path spanning at least two readings"),
    ]:
        print(f"Tick {summary[name]:>6,}   {label}")
    print("\n  End tick     Alive    Births    Mean width    Depth >= 2")
    for (_, phase, i), v in rows.items():
        end = v["start"] + v["ticks"]
        if phase == "hard" and i == 1:
            print("  Risk rises from 144 to 384 per 1024. No restart.")
        width = v["power"]/v["active"] if v["active"] else 0
        print(f"{end:10,} {v['active']:9} {v['births']:9,} {width:13.2f} {v['deep']:13}")
    print(f"\n{sum(v['births'] for v in rows.values()):,} births. "
          f"Longest parent-to-child path {summary['generations']}.")
    print("All 28 measurement rows verified. Structural depth alone does not prove use.")
    print("SHA-256", EXPECTED)


def replay(path):
    print(f"Building the serial simulator. Starting one world at seed {u.CASE}.", flush=True)
    u.run(path, [u.CASE], solo=True)
    show(verify(path))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, help="optionally save the 28 rows to a new CSV")
    args = cli.parse_args()
    if args.out:
        replay(args.out)
    else:
        with tempfile.TemporaryDirectory() as work:
            replay(Path(work)/"one.csv")
