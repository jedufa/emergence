"""Write completed 64-key development checkpoints and verify their final concatenation."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[6]))
from examples.research.duet.experience.headroom.from_birth.transfer import panel, forecast


def assignments():
    for price, keys in panel.ARMS.items():
        for i in range(0, len(keys), 64):
            yield price, keys[i:i+64], f"{price}_{i//64}.csv"


def checkpoint(raw, folder):
    folder.mkdir(exist_ok=True)
    for price, keys, name in assignments():
        output = folder/name
        paths = [raw/price/"main"/panel.labels(k) for k in panel.cases(keys)]
        if output.exists() or not all(p.is_file() for p in paths):
            continue
        rows = []
        for seed, path in zip(keys, paths, strict=True):
            with path.open("rb") as src:
                rows.append(dict(price=price, **forecast.predict.prediction(seed, src)))
        forecast.predict.a.write(output, rows)
        print(name, len(rows), sha256(output.read_bytes()).hexdigest())


def verify(folder, predictions):
    files = [name for _, _, name in assignments()]
    panel.require({f.name for f in folder.iterdir()} == set(files), "incomplete checkpoint inventory")
    expected = predictions.read_bytes()
    header = expected.splitlines(keepends=True)[0]
    joined = [header]
    for name in files:
        rows = (folder/name).read_bytes().splitlines(keepends=True)
        panel.require(len(rows) == 65 and rows[0] == header, "checkpoint header or length")
        joined.extend(rows[1:])
    panel.require(b"".join(joined) == expected, "changed forecasts")
    print("Verified", len(files), "checkpoints by byte comparison with the full forecast")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=HERE/"checkpoints")
    cli.add_argument("--raw", type=Path, help="write completed blocks from developmental prefixes")
    cli.add_argument("--predictions", type=Path, default=HERE/"predictions.csv")
    args = cli.parse_args()
    if args.raw:
        checkpoint(args.raw, args.folder)
    else:
        verify(args.folder, args.predictions)
