"""Replay the source once and branch only for the scheduled connection experiments."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.opening import run as r, follow
from examples.research.duet.experience.origin_link.trace import SEED,require

FIELDS=[SEED]+[4230000001+11939*i for i in range(24)]
EXT="field mode muted_from muted_to affected removed".split()
HEADER=EXT+follow.HEADER[1:]


def customize(cu,level,opening,alt):
    long=opening/"long.cpp"
    s=long.read_text()
    s=r.replace(long,s,"int main(int argc,char** argv)","int earlier_main(int argc,char** argv)")
    s=r.replace(long,s,"Arena& z,LongWatch& w,const Habitat& env","Arena& z,auto& w,const Habitat& env")
    s=r.replace(long,s,"        test.keep=2;","""        test.keep=2;
        if constexpr (requires { w.keep; }) test.keep=w.keep;""")
    long.write_text(s)


def simulate(path,offset=0,stop=25):
    require(0<=offset<stop<=25,"field range")
    path.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as work:
        root=Path(work)
        exe=r.build(root,source=HERE/"stress.cpp",customize=customize)
        with (path/"panel.csv").open("x",newline="") as out,(path/"counts.csv").open("x") as err:
            csv.writer(out,lineterminator="\n").writerow(HEADER)
            out.flush()
            print("i,j,k,source",file=err,flush=True)
            subprocess.run([exe,root/"prefix"],input=f"{offset} {stop}\n",stdout=out,stderr=err,
                           check=True,text=True)
        (path/"prefix.sha256").write_text(sha256((root/"prefix").read_bytes()).hexdigest()+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    simulate(args.out)
