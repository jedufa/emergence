"""Run a new S2400 panel through the existing forecast instrumentation."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.origin_link import forecast

SEEDS = [3950000033 + 9701*i for i in range(1024)]
CONTROL = SEEDS[::64]


@contextmanager
def assigned():
    """Substitute only the two key lists within this standalone process."""
    original = forecast.SEEDS, forecast.CONTROL
    try:
        forecast.SEEDS, forecast.CONTROL = SEEDS, CONTROL
        yield
    finally:
        forecast.SEEDS, forecast.CONTROL = original


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--jobs",type=int,default=8)
    cli.add_argument("--reference",action="store_true",help="run the original analysis on existing raw data")
    args = cli.parse_args()
    if args.jobs<1:
        cli.error("positive worker count required")
    with assigned():
        if args.reference:
            forecast.analyze(args.out,args.out/"reference")
        else:
            forecast.launch(args.out,args.jobs)
