"""Explore intermediate levels of risk using previously studied origins."""
import argparse
from pathlib import Path
import tempfile
import csv
if __package__:
    from . import screen
else:
    import screen

LEVELS = [128,224,288,320,352,384,416,448,480,512]
STEPS = ["evolve","probe","own","blind","inverted","unrelated","immediate","iid"]
ORDER = [(k,s) for k in LEVELS for s in (STEPS[:2] if k<288 else STEPS)]


def run(output,jobs):
    keys=[key for key in screen.cases() if key[2] in (4,8,16,32)]
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/"data.csv"
        screen.run(path,jobs,keys,Path(__file__).with_suffix(".cpp"),[s for k,s in ORDER])
        with path.open() as f,output.open("x",newline="") as g:
            reader=csv.reader(f)
            writer=csv.writer(g,lineterminator="\n")
            writer.writerow(next(reader)+["level"])
            for i,row in enumerate(reader):
                writer.writerow(row+[ORDER[i%len(ORDER)][0]])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=3)
    args=p.parse_args()
    run(args.output,args.jobs)
