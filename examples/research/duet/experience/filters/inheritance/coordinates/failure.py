"""Reconstruct the failed first recorder and its exact original tables."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIGESTS = {
    "panel.cpp": "4f57a17b66c8b21458a06bb48cdbc428e2e5ab368eee25010cf895d8a84ad0e4",
    "windows.csv": "54994409290255f2e4a643a8fe87d672b9ede262c50a75496d3b83b97acf4b62",
    "audit.csv": "0863b93a8aee7f409a9f076decc331021a01e8a0a35ccd0236f7db1f2d882c3f",
}


def recover(out=None):
    if out:
        out.mkdir(parents=True)
    with (HERE/"windows.csv").open(newline="") as src:
        rows = list(csv.reader(src))
    with (HERE/"audit.csv").open(newline="") as src:
        audit = {(x["field"], x["arm"]): x["first_step"] for x in csv.DictReader(src)}
    col = rows[0].index("first_grand")
    for row in rows[1:]:
        # All first detected differences occurred in the first window. The
        # defective observer printed this value in place of its parent's field.
        row[col] = audit[tuple(row[:2])]
    failed = StringIO()
    csv.writer(failed, lineterminator="\n").writerows(rows)
    files = {"panel.cpp": (HERE/"panel.cpp").read_bytes().replace(b"diverged", b"first"),
             "windows.csv": failed.getvalue().encode(), "audit.csv": (HERE/"audit.csv").read_bytes()}
    for name, blob in files.items():
        if sha256(blob).hexdigest() != DIGESTS[name]:
            raise ValueError(f"failure reconstruction differs for {name}")
        if out:
            (out/name).write_bytes(blob)
    print("Failed source and tables reproduced byte for byte")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, help="restore the failed files into a separate new directory")
    recover(cli.parse_args().out)
