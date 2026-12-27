"""One continuous 72,000-tick masked W32 trajectory, selected after inspection."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[4]))
from examples.research.duet.experience.aperiodic import audit, study

KEY = (3810000011, "masked")
DIGEST = "4f6d092b20db72b2e73919d9da62e5d7d4ba0d4bd5d3d71f8aebc24513a2228a"


def replay(verify=False, output=None):
    print("Selected after inspection. Prepared forager, zero extra loci and no tick parity input.")
    print("Starting the unbroken path from seed", KEY[0], flush=True)
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/"one.csv"
        study.run(path, [KEY], solo=True)
        if sha256(path.read_bytes()).hexdigest() != DIGEST:
            raise ValueError("measurement digest differs")
        panel = dict(study.decode(path, [KEY], solo=True))[KEY]
        if output is not None:
            with output.open("xb") as out, path.open("rb") as source:
                shutil.copyfileobj(source, out)
    last = panel["hard", 4]
    print(f"First added unit at {last['first_unit']:,}. First path to an action at {last['first_path']:,}.")
    print(f"First structural path of depth three or more at {last['first_needed']:,}.")
    print("  Tick    Alive   Total births   Depth >= 3    Gather only on gain / loss")
    for v in panel.values():
        print(f"{v['start']+v['ticks']:6} {v['active']:8} {v['born']:14} {v['deep']:12}"
              f" {v['favors']:19} / {v['avoids']}")
    print("Depth bounds possible memory. The two right columns count matched probes.")
    print("Verified 28 windows with SHA-256", DIGEST, flush=True)
    if verify:
        if audit.alternate(KEY[0]) != panel:
            raise ValueError("direct removal differs")
        print("Direct removal in a private host build matched every measurement.")
    return panel


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, help="retain the resulting CSV in a new file")
    cli.add_argument("--verify", action="store_true", help="repeat with a second implementation")
    args = cli.parse_args()
    replay(args.verify, args.out)
