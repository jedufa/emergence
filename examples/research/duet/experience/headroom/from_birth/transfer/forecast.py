"""Seal predictions from developmental prefixes only, using the original threshold reader."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[6]))
from examples.research.duet.experience.headroom.from_birth.transfer import panel
from examples.research.duet.experience.headroom.from_birth.forecast import predict


def predictions(raw):
    for price, seeds in panel.ARMS.items():
        for case in panel.cases(seeds):
            path = raw/price/"main"/panel.labels(case)
            with path.open("rb") as src:
                row = predict.prediction(case[0], src)
            yield dict(price=price, **row)


def seal(raw, out):
    records = list(predictions(raw))
    predict.a.write(out, records)
    return records


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("out", type=Path, help="new file for the fixed forecasts")
    opts = cli.parse_args()
    rows = seal(opts.raw, opts.out)
    print("Predictions", len(rows), "SHA-256", sha256(opts.out.read_bytes()).hexdigest())
