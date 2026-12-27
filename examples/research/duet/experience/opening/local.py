"""Run or analyze an unchanged local crowding rule, from the first to last decision."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import sys
import tempfile

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.opening import analyze as short, follow as f, long_analysis as obs, run as r
from examples.research.duet.experience.upkeep.analyze import require

SEEDS = [4190000093 + 10513*i for i in range(96)]
ARMS = ("K0","K1","K2","K4")
CHECKS = SEEDS[::48]
READY = ["ready"+str(i) for i in range(5)]
PAID = ["parent"+str(i) for i in range(5)]
COUNTS = [*READY,*PAID,"potential","admitted","mutual_gather","rest_pairs","rest_mutual"]
HEADER = ["prefix",*r.DIAG,"first_allowed",*COUNTS,*f.ROOTS,"K",*r.STANDARD[1:]]


def config(name):
    require(name in ARMS,"unknown crowding limit")
    return "own128",int(name[1:])


def customize(cu,level,opening,alternate):
    # The call timing is shared with the opening. Only eligibility is replaced.
    text = cu.read_text()
    place = """    for (int slot = 0; slot < kCapacity; ++slot) {
        site_winner_slots[slot] = static_cast<int>("""
    text = r.replace(cu,text,place,"    gate::prepare(row, action_get, minimum_energy);\n"+place)
    if alternate:
        for index in ("slot","static_cast<int>(candidate)"):
            old = f"gate::allowed(action_get({index}), field<std::uint64_t>(row, kHeaderOffset)[kNextAbsoluteTick])"
            text = r.replace(cu,text,old,f"gate::direct(row, {index}, action_get({index}))")
    else:
        text = r.replace(cu,text,"tick < gate::duration","gate::allowed(act, j)")
    cu.write_text(text)
    old = "gate::allowed(actions[p], w.header()[kNextAbsoluteTick]-1)"
    level.write_text(r.replace(level,level.read_text(),old,"gate::allowed(actions[p], p)"))

    world = opening/"world.cpp"
    text = world.read_text()
    text = r.replace(world,text,"""inline bool allowed(int act,std::uint64_t tick) {
    return act==0 || (act==5 && tick<duration);
}""","""}
#include "degree.hpp"
namespace gate {""")
    start = text.index("// The funnel")
    end = text.index("\nnamespace {",start)
    text = text[:start]+'#include "geometry.hpp"\n'+text[end:]
    text = r.replace(world,text,"gate::allowed(act,step-1)","gate::allowed(act,p)")
    text = r.replace(world,text,"                ++gathers;", """                ++gathers;
                assert(gate::degree[p]>=1 && gate::degree[p]<=gate::ceiling);
                ++gate::proximity.paid[gate::degree[p]];""")
    world.write_text(text.replace("duration","ceiling"))

    source = opening/"long.cpp"
    text = source.read_text()
    text = r.replace(source,text,"    w.q={};","    w.q={};\n    gate::proximity={};")
    text = r.replace(source,text,"(gate::duration && mild && part==1)","gate::ceiling")
    text = r.replace(source,text,"    m.emit();","    m.emit();\n    gate::proximity.emit();")
    text = r.replace(source,text,"(gate::duration && gate::duration!=2400)",
                     "(gate::ceiling>4 || gate::ceiling==3)")
    source.write_text(text.replace("gate::duration","gate::ceiling"))


def build(path,alternate=False):
    mode = "alt" if alternate else "main"
    return r.build(path,mode,r.HERE/"long.cpp",customize=customize)


def one(exe,key,work,solo=False):
    return f.one(exe,key,work,solo,level=config,header=HEADER)


def run(output,seeds,jobs,alternate=False):
    keys = [(s,name) for s in seeds for name in ARMS]
    f.run(output,keys,jobs,compile_study=lambda work:build(work,alternate),simulate=one,header=HEADER)


def controls(root,jobs):
    run(root/"alt.csv",CHECKS,jobs,True)
    with tempfile.TemporaryDirectory() as work:
        exe = f.build(Path(work))
        with (root/"ordinary.csv").open("x",newline="") as out:
            writer = csv.writer(out,lineterminator="\n")
            writer.writerow(f.HEADER)
            for seed in CHECKS:
                writer.writerows(f.one(exe,(seed,"P0"),Path(work))[0])


def check_controls(root):
    controls = []
    ordinary = [f.HEADER]
    with (root/"panel.csv").open(newline="") as src:
        reader = csv.reader(src)
        controls.append(next(reader))
        for row in reader:
            if int(row[HEADER.index("seed")]) not in CHECKS:
                continue
            controls.append(row)
            if row[HEADER.index("K")]=="0":
                ordinary.append(row[:1+len(r.DIAG)]+row[HEADER.index("height"):])
    for name,target in (("alt",controls),("ordinary",ordinary)):
        with (root/(name+".csv")).open(newline="") as src:
            require(list(csv.reader(src))==target,"changed "+name+" control")


def check_local(v,first,level):
    if v is first:
        short.check_funnel(dict(v,with_gather=v["first_allowed"]),level)
        require(not v["with_gather"] or 0<v["adjacent"]<=v["with_gather"]<=(v["first_birth"] or 512),
                "first gathering opportunity")
        require(not v["first_allowed"] or 0<v["with_gather"]<=v["first_allowed"],"admission order")
        require(level!=4 or v["first_allowed"]==v["with_gather"],"blocked unrestricted gatherer")
    require(v["first_allowed"]==first["first_allowed"],"changed first admission")
    require(sum(v[k] for k in READY)<=v["gathers"] and v["parent0"]==0 and
            sum(v[k] for k in PAID)==v["gather_parents"] and
            all(v[PAID[i]]<=(v[READY[i]] if i<=level else 0) for i in range(5)),
            "gatherers by occupancy")
    candidates = sum(i*v[key] for i,key in enumerate(READY))
    require(v["mixed"]+v["gathering"]<=v["mutual_gather"]<=v["admitted"]<=v["potential"]<=candidates
            and v["resting"]<=v["rest_mutual"]<=v["rest_pairs"]<=2*v["decisions"]
            and v["admitted"]<=sum(i*v[READY[i]] for i in range(1,level+1))
            and (level or not v["first_allowed"])
            and (level!=4 or v["admitted"]==v["potential"]),"local admissions")


def describe(v,t):
    # The law can omit gathering parents from pure-food probes on every
    # interval. Keep raw counters, do not summarize those comparisons.
    for field in ("flag","response","probe_count"):
        del v[field]
    v["first_allowed"]=t["source",1]["first_allowed"]
    for k in COUNTS:
        v[k]=sum(x[k] for (p,i),x in t.items() if p in ("source","hard"))
        v["early_"+k]=t["source",1][k]
    for phase in ("source","hard"):
        windows = [x for (p,i),x in t.items() if p==phase]
        for k in ("births","resting","mixed","gathering","decisions","potential","admitted","mutual_gather"):
            v[phase+"_"+k]=sum(x[k] for x in windows)


def aggregate(group,result):
    def total(k):
        return sum(v[k] for v in group)
    def count(k):
        return sum(v[k]>0 for v in group)
    for k in ("with_gather","first_allowed","potential","admitted","mutual_gather","gather_parents"):
        result["seen_"+k]=count(k)
    for k in COUNTS:
        result[k]=total(k)
        result["early_"+k]=total("early_"+k)
    for phase in ("source","hard"):
        for k in ("births","resting","mixed","gathering","decisions","potential","admitted","mutual_gather"):
            result[phase+"_"+k]=total(phase+"_"+k)


def effects(cases,seeds=SEEDS):
    for base in ("K0","K4"):
        for name in ("K1","K2","K4"):
            if name==base:
                continue
            for metric in ("alive4800","alive57600","alive72000"):
                yield obs.compare(cases,seeds,21,name,base,metric)
    for name in ("K1","K2","K4"):
        for branch in ("short","third"):
            yield obs.compare(cases,seeds,21,name,name,"alive72000",branch)


def select(cases,seeds=SEEDS):
    priority = sorted(seeds,key=lambda seed: sha256(str(seed).encode()).digest())
    for endpoint in ("alive72000","alive57600","alive4800",None):
        for name in ("K1","K2","K4","K0"):
            for seed in priority:
                if not endpoint or cases[seed,name][endpoint]:
                    return seed,name


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--jobs",type=int,default=2)
    cli.add_argument("--start",type=int,default=0,help="inclusive origin index")
    cli.add_argument("--stop",type=int,default=len(SEEDS),help="exclusive origin index")
    choice = cli.add_mutually_exclusive_group()
    choice.add_argument("--controls",action="store_true")
    choice.add_argument("--analyze",action="store_true")
    choice.add_argument("--verify",action="store_true")
    args = cli.parse_args()
    if args.jobs<1 or not 0<=args.start<args.stop<=len(SEEDS):
        cli.error("invalid jobs or range")
    if args.controls:
        controls(args.root,args.jobs)
    elif args.analyze:
        print("Selected",*obs.analyze(args.root/"panel.csv",args.root/"res",study=sys.modules[__name__]))
    elif args.verify:
        obs.verify(args.root,study=sys.modules[__name__])
    else:
        run(args.root/"panel.csv",SEEDS[args.start:args.stop],args.jobs)


if __name__=="__main__":
    main()
