"""Withdraw gathering eligibility after the chosen local-law population enters risk."""
import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[5]))
from examples.research.duet.experience.opening import long_analysis, run
from examples.research.duet.experience.opening.gradual import audit, panel
from examples.research.duet.experience.upkeep.run import require

SEED = 4271637354
FIELDS = [SEED] + [4060000011+10193*i for i in range(8)]
HEADER = ["field", "withdrawn", *panel.HEADER]


def customize(cu, level, opening, alternate):
    panel.customize(cu, level, opening, alternate)
    degree = opening/"degree.hpp"
    body = run.replace(degree, degree.read_text(), "unsigned rule, stage;",
                       "unsigned rule, stage;\nbool withdrawn=false;")
    place = "    assert(ceiling==check && ceiling<=4);"
    degree.write_text(run.replace(degree, body, place, place+"""
    assert(rule==2 && ceiling==2);
    if (withdrawn) {
        assert(tick>=57600);
        ceiling=0;
    }"""))
    src = opening/"long.cpp"
    body = run.replace(src, src.read_text(), "    m.emit();",
                       "    std::cout<<env.seed<<','<<gate::withdrawn<<','; m.emit();")
    start = body.index("    w.pool=false;")
    end = body.index("    return std::cout.flush() ? 0 : 1;", start)
    fork = """    w.pool=false;
    assert(!solo && arm=="pool128" && gate::rule==2 &&
           z->w.header()[kNextAbsoluteTick]==57600 && z->live());
    for (unsigned field:{KEYS}) {
        const Habitat field_env(field,interleaved,2,limit,60);
        for (bool withdrawn:{false,true}) {
            gate::withdrawn=withdrawn;
            for (std::string phase:{"short","third","hard"}) {
                auto copy=std::make_unique<Arena>(*z);
                auto b=w;
                for (int i=1;i<=4;++i) window(seed,arm,*copy,b,field_env,phase,i,nullptr);
            }
        }
    }
""".replace("KEYS", ",".join(f"{key}u" for key in FIELDS))
    src.write_text(body[:start]+fork+body[end:])


def run_panel(alternate=False):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        exe = run.build(root, "alt" if alternate else "main", source=run.HERE/"long.cpp", customize=customize)
        prefix = root/"starting.bin"
        raw = subprocess.check_output([exe, prefix], input=f"{SEED} pool128 2\n", text=True)
        digest = sha256(prefix.read_bytes()).hexdigest()
        rows = [r[:2]+[digest]+r[2:] for r in csv.reader(raw.splitlines())]
        return audit.encode(HEADER, rows)


def reference():
    data = audit.join(HERE/"repeat")
    reader = csv.reader(io.StringIO(data.decode(), newline=""))
    require(next(reader)==panel.HEADER, "repeat header")
    matches = [rows for seed,name,rows in audit.restore(reader, panel.REPEAT)
               if seed==SEED and name=="SL"]
    require(len(matches)==1, "selected local-law history")
    return matches[0]


def analyze(data):
    reader = csv.reader(io.StringIO(data.decode(), newline=""))
    require(next(reader)==HEADER, "branch header")
    old = reference()
    source = [next(reader, None) for _ in range(24)]
    require(source==[[str(SEED),"0",*row] for row in old[:24]], "development drift")
    episodes = []
    for field in FIELDS:
        for withdrawn in (0,1):
            rows = [next(reader, []) for _ in range(12)]
            require(all(r[:2]==[str(field),str(withdrawn)] for r in rows), "branch identity")
            complete = old[:24] + [r[2:] for r in rows]
            if field==SEED and not withdrawn:
                require(complete==old, "unmodified challenge failed to replay")
            t = long_analysis.validate(SEED,"SL",complete,study=audit)
            for _ in long_analysis.restrictions(SEED,"SL",t):
                pass
            for phase in ("short","third","hard"):
                branch = [t[phase,i] for i in range(1,5)]
                def total(k):
                    return sum(v[k] for v in branch)
                require(not withdrawn or not (total("gather_parents") or total("admitted")), "still open")
                require(phase!="hard" or not total("altered"), "altered intact")
                episodes.append(dict(field=field, withdrawn=withdrawn, phase=phase,
                                     end=branch[-1]["active"], deep_end=branch[-1]["deep"],
                                     **{k:total(k) for k in ("ticks","decisions","births","resting","mixed",
                                                              "gathering","gather_parents","admitted","altered")}))
    require(next(reader, None) is None, "trailing record")
    return audit.table(episodes)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path, help="rerun from tick zero in a new directory")
    cli.add_argument("--evidence",type=Path, default=HERE/"withdrawal")
    cli.add_argument("--alternate", action="store_true", help="compare a second occupancy build against --evidence")
    args = cli.parse_args()
    if args.alternate and not args.out:
        cli.error("--alternate requires --out")
    if args.out:
        args.out.mkdir(parents=True)
        data = run_panel(args.alternate)
        (args.out/"panel.csv").write_bytes(data)
        (args.out/"episodes.csv").write_bytes(analyze(data))
        if args.alternate:
            require((args.evidence/"panel.csv").read_bytes()==data, "different alternate observations")
            print("The alternative implementation reproduced every reporting row.")
    else:
        data = (args.evidence/"panel.csv").read_bytes()
        require((args.evidence/"episodes.csv").read_bytes()==analyze(data), "wrong episodes")
    print("Verified the unmodified repeat rows and 54 challenge branches from one origin.")
