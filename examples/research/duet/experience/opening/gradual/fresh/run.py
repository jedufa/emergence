"""Generate paired stationary K2 histories under two payment laws."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[6]))
from examples.research.duet.experience.opening import follow, local, run as base
from examples.research.duet.experience.opening.gradual import panel
from examples.research.duet.experience.upkeep.run import require

SEEDS = tuple(3970000037+13043*i for i in range(256))
ARMS = ("PL","SL")
KEYS = [(seed,name) for seed in SEEDS for name in ARMS]
CHECKS = {SEEDS[0],SEEDS[128]}
PHASES = ("short","third","fourth","hard")
SPEC = follow.SPEC[:24]+[(p,i) for p in PHASES for i in range(1,5)]
HEADER = local.HEADER


def customize(cu, level, opening, alternate):
    local.customize(cu, level, opening, alternate)
    source = opening/"long.cpp"
    body = base.replace(source, source.read_text(), '    } else test.inspect=true;', '''    } else if (phase=="fourth") {
        test.replace=4;
        test.from=3;
    } else test.inspect=true;''')
    source.write_text(base.replace(source, body, '{"short","third"}', '{"short","third","fourth"}'))


def simulate(exe, key, work):
    seed,name = key
    arm,degree = panel.config(name)
    require(degree==2 and name in ARMS, "wrong local law")
    prefix = work/"prefix.bin"
    result = subprocess.check_output([exe,prefix],input=f"{seed} {arm} 2\n",text=True)
    digest = sha256(prefix.read_bytes()).hexdigest()
    rows = [[digest,*r] for r in csv.reader(result.splitlines())]
    require(len(rows)==len(SPEC), "wrong row count")
    for row,(phase,part) in zip(rows,SPEC):
        require(len(row)==len(HEADER) and row[HEADER.index("K")]=="2" and
                row[HEADER.index("seed"):HEADER.index("start")]==[str(seed),arm,phase,str(part)],
                "wrong episode")
    return rows, []


def alternate_keys(root):
    selected = []
    with (root/"panel.csv").open(newline="") as src:
        reader = csv.reader(src)
        require(next(reader)==HEADER, "main header")
        for seed,name in KEYS:
            rows = [next(reader, []) for _ in SPEC]
            require(all(len(row)==len(HEADER) for row in rows), "incomplete main panel")
            final = dict(zip(HEADER,rows[-1]))
            require((final["seed"],final["arm"],final["phase"],final["part"])==
                    (str(seed),panel.config(name)[0],"hard","4"), "wrong identity")
            if seed in CHECKS or int(final["active"])>0:
                selected.append((seed,name))
        require(next(reader,None) is None, "trailing main records")
    return selected


def generate(root,jobs,controls):
    keys = alternate_keys(root) if controls else KEYS
    root.mkdir(exist_ok=True,parents=True)
    def build(tmp):
        return base.build(tmp,"alt" if controls else "main",base.HERE/"long.cpp",customize=customize)
    follow.run(root/("alt.csv" if controls else "panel.csv"),keys,jobs,compile_study=build,
               simulate=simulate,header=HEADER)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--jobs",type=int,default=3,choices=(1,2,3))
    cli.add_argument("--controls",action="store_true")
    args = cli.parse_args()
    generate(args.out,args.jobs,args.controls)
