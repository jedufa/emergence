"""Follow all reversion branches even when the baseline went extinct."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.filters.inheritance import analyze as a,run as r,screen as s
from examples.research.duet.experience.opening import follow
from examples.research.duet.experience.origin_link.trace import require

SELECT=4060030590
NEW=[4218000013+10289*i for i in range(12)]
MODES=("normal","third","frozen","both")


def customize(cu,level,opening,alt):
    r.source.customize(cu,level,opening,alt)
    panel=opening.parent/"filters/inheritance/lineage.cpp"
    panel.write_text(r.build.replace(panel,panel.read_text(),"int main(int argc,","int initial_panel(int argc,"))
    path=opening/"long.cpp"
    path.write_text(r.build.replace(path,path.read_text(),"mild ? 144 : 384,true,test,w);",
        """mild ? 144 : 384,[&](){
            if constexpr (requires { w.freeze; }) return !w.freeze;
            return true;
        }(),test,w);"""))


def futures(key):
    for field in [key]+(NEW if key==SELECT else []):
        for mode in range(3 if key==field else 4):
            yield field,mode


def shadow_adapter(cu,level,opening,alt):
    customize(cu,level,opening,alt)
    panel=opening.parent/"filters/inheritance/exception.cpp"
    panel.write_text(r.build.replace(panel,panel.read_text(),"int main(int argc,","int post_mark(int argc,"))


def simulate(root,jobs,shadow=False):
    root.mkdir()
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=r.build.build(Path(work),source=HERE/("shadow.cpp" if shadow else "exception.cpp"),
                          customize=shadow_adapter if shadow else customize)
        changes=r.edits()["IR"]
        def one(i):
            path=root/str(i)
            path.mkdir()
            with (path/"input").open("x") as f:
                print(s.SEED,len(changes),file=f)
                for v in changes:
                    print(*v,file=f)
                for field in r.FIELDS[i::jobs]:
                    print(field,file=f)
            with (path/"input").open() as src,(path/"windows").open("x") as out,(path/"log").open("x") as log:
                subprocess.run([exe,path/"prefix",path/"source",path],stdin=src,stdout=out,stderr=log,check=True)
            print("finished",i,flush=True)
        list(pool.map(one,range(jobs)))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--jobs",type=int,default=3)
    cli.add_argument("--shadow",action="store_true")
    args=cli.parse_args()
    simulate(args.out,args.jobs,args.shadow)
