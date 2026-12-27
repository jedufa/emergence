"""Audit continuous trajectories, then score the ten fixed paired effects."""
import argparse
import csv
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[4]))
from examples.research.duet.experience.cycles import run
from examples.research.duet.experience.upkeep import analyze as a


def records(panel, garden, keys=run.KEYS):
    def load(f, header):
        with f.open(newline="") as src:
            r = csv.reader(src)
            a.require(next(r, None)==header, "header")
            return list(r)
    live, tests = load(panel, run.HEADER), load(garden, run.GARDEN)
    a.require(len(live)==72*len(keys) and len(tests)==6*len(keys), "incomplete set")
    summary = {}
    for i, key in enumerate(keys):
        seed, route = key
        prev, tick = 256, 0
        for period in (1, 2, 3):
            start = 72*i + 24*(period-1)
            n = earlier = recent = births = 0
            for part, r in enumerate(live[start:start+24], 1):
                a.require(len(r)==len(run.HEADER) and r[:5]==list(map(str,(seed,route,period,part,tick))),
                          "bad episode or discontinuity")
                v = dict(zip(run.HEADER[5:], map(int,r[5:])))
                t, d, b, prev_n = v["ticks"], v["decisions"], v["births"], prev
                prev = v["active"]
                a.require(min(v.values())>=0 and t<=2400 and bool(t)==bool(prev_n) and
                          (not prev or t==2400) and t<=d<=512*t and v["breeders"]<=b<=d//2 and
                          v["deep"]<=v["wide"]<=prev<=min(prev_n+b,512) and
                          v["power"]<=prev*6 and v["largest"]<=6 and v["max_birth"]<=6 and
                          v["good"]+v["bad"]<=v["gathers"]<=d and not v["altered"] and
                          v["older"]+v["newer"]+v["both"]<=v["eligible"]<=prev and
                          (part>=22 or not v["eligible"]), "demography, inheritance or probe count")
                tick += t
                births += b
                n += v["eligible"]
                earlier += v["older"]
                recent += v["newer"]
            rec = dict(seed=seed,route=route,period=period,timing=route[period-1],tick=tick,
                       active=prev,births=births,eligible=n,earlier=earlier,recent=recent,
                       live=a.ratio(earlier-recent,n))
            for j, policy in enumerate(("own","fixed")):
                row = tests[i*6+(period-1)*2+j]
                a.require(row[:5]==[str(seed),route+"_"+str(period),policy,str(prev),str(prev*48)]
                          and len(row)==9 and all(0<=int(x)<=prev*48 for x in row[5:]), "assay mismatch")
                rec[policy] = a.ratio(int(row[6])-int(row[7]),48*prev)
                if policy=="own":
                    pp,pn,np,nn = map(int,row[5:])
                    rec["early_effect"] = a.ratio(pp+pn-np-nn,96*prev)
                    rec["recent_effect"] = a.ratio(pp+np-pn-nn,96*prev)
                    a.require(rec["early_effect"]-rec["recent_effect"]==rec["own"],"decomposition")
            summary[seed,route,period] = rec
    return summary


def differences(x, y):
    x1,x2,x3 = x
    y1,y2,y3 = y
    return (y1-x1,x2-y2,y3-x3,x2-x1+y1-y2,x2-x3+y3-y2)


def effects(data):
    for name in ("live","own"):
        pairs = [differences(*([data[s,r,i][name] for i in (1,2,3)] for r in ("121","212")))
                 for s, route in run.KEYS if route=="121"]
        for label, xs in zip(("first","second","return","switch1","switch2"),zip(*pairs)):
            counts = a.exact(xs)
            counts["adjusted"] = min(1,10*counts["p"])
            yield dict(metric=name,effect=label,**counts)


def strict(data, key, metric):
    return int(all((1 if lag=="2" else -1)*10*data[key+(i,)][metric]>1
                   for i,lag in enumerate(key[1],1)))


def paths(data):
    for i, key in enumerate(run.KEYS):
        flags = {m:strict(data,key,m) for m in ("live","own","fixed")}
        yield dict(index=i,seed=key[0],route=key[1],**flags,both=flags["live"]*flags["own"])


def analyze(root, out):
    data = records(root/"panel.csv",root/"garden.csv")
    flags = list(paths(data))
    out.mkdir(parents=True)
    a.write(out/"periods.csv",data.values())
    a.write(out/"effects.csv",effects(data))
    a.write(out/"paths.csv",flags)
    return next((r["index"] for r in flags if r["both"]), None)


def check_one(root, index, replay=False):
    key = run.KEYS[index]
    for name, n in (("panel",72),("garden",6)):
        full = (root/(name+".csv")).read_bytes().splitlines(keepends=True)
        single = root/"solo"/(name+".csv")
        a.require(single.read_bytes()==b"".join([full[0],*full[1+index*n:1+(index+1)*n]]),
                  "independent replay does not match")
    if replay:
        with tempfile.TemporaryDirectory() as tmp:
            live, fixed = run.one(run.build(tmp),key)
            for name, text, fields in (("panel",live,run.HEADER),("garden",fixed,run.GARDEN)):
                a.require((root/"solo"/(name+".csv")).read_text()==",".join(fields)+"\n"+text,
                          "fresh replay mismatch")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("out",type=Path)
    args = cli.parse_args()
    print("First strict joint match",analyze(args.root,args.out))
