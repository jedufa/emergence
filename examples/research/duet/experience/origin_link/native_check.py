"""Cross-check every all_births.py output cell with the native host's mutation code.

From the repository root, with the original S2400 shared replay directory RAW
and the directory ALL containing windows.csv and periods.csv, run

    python3 -BS examples/research/duet/experience/origin_link/native_check.py RAW ALL

To recreate these inputs in new directories, first run

    python3 -BS examples/research/duet/experience/origin_link/replay.py --out fresh
    python3 -BS examples/research/duet/experience/origin_link/all_births.py fresh/raw fresh/all

Then pass fresh/raw and fresh/all to this checker. Requires g++ with C++20 on a
little-endian host. No simulations, snapshot reads or Python mutation routines are
used in the check. It shares the event tape and the engine's RNG and genome code.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
HEADERS={
    "W":"step living input_0 motor_2_0 edge_1_2 edge_0_1 edge_0_2 compare aligned all_five both "
        "born aligned_births single pair edited any_parent joint_births pair_failed single_pair_failed",
    "P":"first uid parent_a parent_b donor_a donor_b parental standalone before_pair mode unedited "
        "final changes_a changes_b width_a width_b joint last peak peak_step duration descendants aligned_descendants",
}


def check(raw,tables):
    ledger=(raw/"ledger.csv").read_bytes()
    expected=json.loads((HERE.parent/"opening/shared.json").read_text())["files"]["ledger.csv"]
    if sha256(ledger).hexdigest()!=expected:
        raise ValueError("unrecognized S2400 ledger")
    with (raw/"events.bin").open("rb") as events, tempfile.TemporaryDirectory() as work:
        for record in csv.DictReader(ledger.decode().splitlines()):
            if sha256(events.read(int(record["events"])*48)).hexdigest()!=record["events_sha256"]:
                raise ValueError("changed event tape")
        if events.read(1):
            raise ValueError("trailing events")
        events.seek(0)
        exe=Path(work)/"native"
        subprocess.run(["g++","-std=c++20","-O1","-DDUET_UNITS=2","-fno-strict-aliasing",
                        HERE/"native_check.cpp","-o",exe],check=True)
        result=subprocess.run([exe],stdin=events,stdout=subprocess.PIPE,text=True,check=True)
    records=csv.reader(result.stdout.splitlines())
    for tag,name,count in (("W","windows.csv",28),("P","periods.csv",3)):
        with (tables/name).open(newline="") as src:
            rows=csv.reader(src)
            if next(rows,None)!=HEADERS[tag].split():
                raise ValueError("unexpected header in "+name)
            for i in range(count):
                row=next(rows,[])
                if len(row)!=len(HEADERS[tag].split()) or [tag,*row]!=next(records,None):
                    raise ValueError(f"{name} row {i+1} disagrees with native reconstruction")
            if next(rows,None) is not None:
                raise ValueError("trailing data in "+name)
    if next(records,None) is not None:
        raise ValueError("extra native rows")
    print("Native event audit matched all cells across 28 windows and 3 periods.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("raw",type=Path)
    cli.add_argument("tables",type=Path)
    args=cli.parse_args()
    check(args.raw,args.tables)
