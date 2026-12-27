"""Cross-check the five return paths and sixteen alternative calendars."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile

if __package__:
    from . import replay as r
else:
    import replay as r

require = r.a.require


def check_shared(root):
    for name in ("path","ancestry","assay"):
        ref = r.read(root/"ABA"/(name+".raw"))
        scale = 2 if name=="assay" else 1
        for mode, count in (("fork",84),("fixed",28),("AAA",28),("long",80)):
            other = r.read(root/mode/(name+".raw"))
            require(other[:count*scale]==ref[:count*scale],name+" diverged on "+mode)
        if name!="assay":
            for i in (0,8):
                prefix = r.read(root/f"wait{i}"/(name+".raw"))
                require(prefix==[row[8:] if name=="path" else row for row in ref[:56]],
                        "alternative future launched from different population")


def alternatives(root):
    for offset in (0,8):
        directory = root/f"wait{offset}"
        tests = iter(r.read(directory/"assay.raw"))
        rows = iter(r.read(directory/"table.raw"))
        for index in range(offset,offset+8):
            mild, hard = 3821000039+9973*index, 3831000051+99991*index
            live, at = 496, 144000
            for wait in range(0,172801,57600):
                scores = {}
                for policy in ("own","fixed"):
                    row = next(tests)
                    require(row[:3]==[str(mild),str(wait),policy],"alternative assay key")
                    scores[policy] = r.preference(row)
                    if policy=="own":
                        source = int(row[3])
                    require(int(row[3])==source and (live or not source) and
                            (wait or source==496),"alternative assay count")
                live = source
                for mode in (("intact","short","third") if wait==172800 else ("intact",)):
                    row = next(rows)
                    require(len(row)==13 and row[:4]==list(map(str,(index,mild,hard,wait))) and
                            row[5:7]==[str(source),mode],"alternative order")
                    clock = int(row[4])
                    require(at<=clock<=144000+wait and (not source or clock==144000+wait),
                            "calendar discontinuity")
                    at = clock
                    ticks,end,decisions,births,altered,paid = map(int,row[7:])
                    require(0<=ticks<=14400 and bool(ticks)==bool(source) and
                            0<=end<=min(512,source+births) and (not end or ticks==14400) and
                            ticks<=decisions<=ticks*512 and 0<=2*births<=decisions and
                            0<=paid<=decisions and 0<=altered<=decisions and
                            (mode!="intact" or not altered),"alternative challenge counts")
                    yield dict(index=index,mild=mild,hard=hard,wait=wait,clock=clock,source=source,
                               mode=mode,ticks=ticks,active=end,decisions=decisions,births=births,
                               altered=altered,paid=paid,**scores)
        require(next(tests,None) is None and next(rows,None) is None,"extra alternative records")


def analyze(root, out, ref):
    trajectories = {m:r.check(root/m,m,ref) for m in r.MODES}
    check_shared(root)
    rows = list(alternatives(root))
    summary = []
    for wait,mode in dict.fromkeys((x["wait"],x["mode"]) for x in rows):
        subset = [v for v in rows if (v["wait"],v["mode"])==(wait,mode)]
        base = {v["index"]:v for v in rows if v["mode"]=="intact" and
                v["wait"]==(0 if mode=="intact" else wait)}
        diff = [int(bool(v["active"]))-int(bool(base[v["index"]]["active"])) for v in subset]
        summary.append(dict(wait=wait,mode=mode,available=sum(v["source"]>0 for v in subset),
                            earlier=sum((v["own"] or 0)>.10 for v in subset),
                            recent=sum((v["own"] or 0)<-.10 for v in subset),
                            alive=sum(v["active"]>0 for v in subset),
                            vs="wait0" if mode=="intact" else "intact",
                            wins=diff.count(1),losses=diff.count(-1),ties=diff.count(0)))
    out.mkdir(parents=True)
    r.a.write(out/"windows.csv",(v for tr in trajectories.values() for v in tr))
    r.a.write(out/"waits.csv",rows)
    r.a.write(out/"effects.csv",summary)


def generate(root):
    def batch(i):
        d = root/f"wait{i}"
        d.mkdir()
        with (d/"path.raw").open("xb") as file:
            subprocess.run([wait,d/"assay.raw",d/"table.raw",d/"ancestry.raw"],
                           input=f"{i} {i+8}\n".encode(),stdout=file,check=True)
    root.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(2) as pool:
        exe = r.build(Path(tmp))
        list(pool.map(lambda m:r.simulate(root/m,m,exe),r.MODES))
        wait = r.build(Path(tmp),"wait.cpp")
        list(pool.map(batch,(0,8)))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--direct",type=Path)
    cli.add_argument("--simulate",action="store_true")
    args = cli.parse_args()
    if args.simulate:
        generate(args.root)
    analyze(args.root,args.out,args.direct)
