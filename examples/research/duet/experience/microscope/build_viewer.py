"""Bundle the verified, retrospective W32 clip for a local browser."""
import argparse
import base64
import csv
from hashlib import sha256
import io
import json
from pathlib import Path

if __package__:
    from . import extract
else:
    import extract


DECISION_HASH = "19ee4568632afb1f5220844ee0265229ebafb6083704998ca3ebc49800cf52cc"


def choices(path, data):
    raw = path.read_bytes()
    extract.require(sha256(raw).hexdigest() == DECISION_HASH, "unexpected thrift witness")
    rows = list(csv.reader(io.StringIO(raw.decode("ascii"))))
    frame = data["frames"][extract.FOCUS["tick"] - extract.FIRST]
    uid = extract.FOCUS["uid"]
    resident = next(a for a in frame["agents"] if a[0] == uid)
    extract.require(rows[-1] == ["payment", str(resident[6])], "payment differs")
    pair = []
    # The first two cases leave both connections in place. Subsequent
    # edge-removal experiments are outside this viewer.
    for i, row in enumerate(rows[:2]):
        v = list(map(int, row))
        extract.require(v[:4] == [frame["tick"], uid, resident[1], resident[3]]
                        and v[6:10] == [resident[7], -1, -1, i], "witness identity")
        h = v[10:13]
        states = v[40:43]
        scores = v[50:57]
        extract.require(v[57] == scores.index(max(scores))
                        and v[58] == scores.count(max(scores)) == 1, "winner")
        pair.append(dict(history=h, state=states, scores=scores))
    extract.require(pair[0] == frame["focus"] and pair[0]["history"] == [41, 47, 47]
                    and pair[1]["history"] == [55, 47, 47], "clip and test do not align")
    return pair


def build(directory, witness, target):
    data, _ = extract.check(directory)
    lab = choices(witness, data)
    encoded = base64.b64encode((directory / "frames.json.gz").read_bytes()).decode("ascii")
    source = Path(__file__).with_name("viewer.html.in").read_text(encoding="utf-8")
    for marker, payload in (("__FRAMES__", encoded), ("__LAB__", json.dumps(lab, separators=(",", ":")))):
        extract.require(source.count(marker) == 1, "bundle placeholder")
        source = source.replace(marker, payload)
    with target.open("x", encoding="utf-8", newline="") as output:
        output.write(source)
    print(f"{target.name}  {target.stat().st_size:,} bytes  {sha256(target.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path, help="directory with microscope world.raw and frames.json.gz")
    cli.add_argument("witness", type=Path, help="thrift decision.raw")
    cli.add_argument("target", type=Path, help="new .html file")
    args = cli.parse_args()
    build(args.directory, args.witness, args.target)
