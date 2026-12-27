"""Rebuild all 40,960 windows and both paired tests, with optional raw cross-check."""
import argparse
import csv
from hashlib import sha256
import io
from itertools import combinations
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.opening import follow, long_analysis
from examples.research.duet.experience.opening.gradual import audit
from examples.research.duet.experience.origin_link.independent.verify import render
from examples.research.duet.experience.origin_link.no_new import frames, measure, run
from examples.research.duet.experience.upkeep.run import require

HEADER = run.HEADER
DATA = HERE/"data"


def reader(blob,columns):
    src = csv.reader(io.StringIO(blob.decode(),newline=""))
    require(next(src,None)==columns,"observation header")
    return src


def control(seed,rows,baseline):
    old = [next(baseline,[]) for _ in follow.SPEC]
    long_analysis.validate(seed,run.ARM,old)
    expected = [r for key,r in zip(follow.SPEC,old) if key in follow.SOLO]
    observed = [r[:1]+r[1+len(run.EXTRA):] for key,r in zip(run.SPEC,rows) if key in follow.SOLO]
    require(observed==expected,"development or ordinary outcome differs from original driver")


def analysis(data,controls,states=None,folder=None,seeds=run.SEEDS,checks=run.CONTROL):
    require((states is None)!=(folder is None),"need states or raw directory")
    records,branches,full,collected = [],[],[],[]
    windows = reader(data,HEADER)
    baseline = reader(controls,follow.HEADER)
    for seed in seeds:
        rows = measure.restore(windows)
        t = measure.validate(seed,rows)
        b = {phase:measure.branch(seed,t,phase) for phase in run.PHASES}
        branches.extend(b.values())
        records.append(measure.origin(seed,t,rows[0][0],b))
        full.extend(rows)
        if seed in checks:
            control(seed,rows,baseline)
        if folder:
            collected.extend(frames.extract(folder/"snapshots",seed,t,b))
    require(next(windows,None) is None and next(baseline,None) is None,"trailing observation")
    panel = audit.encode(HEADER,full)
    if folder:
        states = audit.encode(frames.HEADER,collected)
        require((folder/"panel.csv").read_bytes()==panel,"full window reconstruction failed")
    expected = frames.check(states,branches)
    if folder:
        require({p.name for p in (folder/"snapshots").iterdir()}==expected,"unexpected native frames")
    primary = [measure.test(records,*pair) for pair in measure.PRIMARY]
    other = [measure.contrast(records,*pair)
             for pair in combinations(("hard","frozen","fourth","third"),2)
             if pair not in measure.PRIMARY]
    outcomes = ("at2400","at4800","at57600","hard","frozen","third","fourth")
    totals = dict(origins=len(records),**{k:sum(v[k]>0 for v in records) for k in outcomes},
                  **{k:sum(v[k] for v in records) for k in ("births","ticks","decisions","paid")})
    digest = {k:dict(bytes=len(blob), rows=blob.count(b"\n")-1, sha256=sha256(blob).hexdigest())
              for k,blob in (("panel.csv",panel),("control.csv",controls),("states.csv",states))}
    receipt = dict(counts=totals, joint_pass=all(v["passed"] for v in primary), files=digest)
    outputs = {"origins.csv":render(records),"branches.csv":render(branches),
               "summary.csv":render(list(measure.aggregate(branches))),
               "tests.csv":render(primary),"descriptive.csv":render(other),
               "control.csv":controls,"states.csv":states,
               "records.json":(json.dumps(receipt,indent=2)+"\n").encode()}
    outputs.update(audit.split(data))
    return outputs


def subset(evidence,name,header,seed):
    rows = reader((evidence/name).read_bytes(),header)
    return audit.encode(header,(r for r in rows if int(r[header.index("seed")])==seed))


def compare_one(folder,evidence,index):
    seed = run.SEEDS[index]
    all_rows = reader(audit.join(evidence,HEADER),HEADER)
    for _ in range(index+1):
        wanted = measure.restore(all_rows)
    require(audit.encode(HEADER,wanted)==(folder/"panel.csv").read_bytes(),"individual history changed")
    controls = subset(evidence,"control.csv",follow.HEADER,seed)
    if seed in run.CONTROL:
        require((folder/"control.csv").read_bytes()==controls,"different original replay")
    result = analysis(audit.compact(folder,HEADER),controls,folder=folder,seeds=[seed])
    require(result["states.csv"]==subset(evidence,"states.csv",frames.HEADER,seed),"native digest drift")
    print("Matched seed",seed,"across all 40 observations and every living boundary.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence",type=Path,default=DATA)
    cli.add_argument("--raw",type=Path,help="check complete observations, controls and native state")
    cli.add_argument("--write",type=Path,help="create a new evidence directory from --raw")
    cli.add_argument("--index",type=int,choices=range(1024),metavar="0..1023",
                     help="verify a single replay from --raw")
    args = cli.parse_args()
    if args.index is not None:
        if not args.raw or args.write:
            cli.error("single-history comparison requires --raw and cannot write evidence")
        compare_one(args.raw,args.evidence,args.index)
        return
    if args.write and not args.raw:
        cli.error("--write requires --raw")
    if args.raw:
        out = analysis(audit.compact(args.raw,HEADER),(args.raw/"control.csv").read_bytes(),folder=args.raw)
    else:
        out = analysis(audit.join(args.evidence,HEADER),(args.evidence/"control.csv").read_bytes(),
                       states=(args.evidence/"states.csv").read_bytes())
    if args.write:
        args.write.mkdir(parents=True)
        for name,blob in out.items():
            (args.write/name).write_bytes(blob)
    else:
        require({p.name for p in args.evidence.glob("entered_*.csv")}==
                {n for n in out if n.startswith("entered_")},"different observation table set")
        for name,blob in out.items():
            require((args.evidence/name).read_bytes()==blob,"different evidence "+name)
    print("Verified 1,024 origins, 16 controls, 40,960 windows and both paired comparisons.")
    if args.raw:
        print("Raw observations and all native frames verified, including inherited strand membership.")


if __name__=="__main__":
    main()
