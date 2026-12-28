"""Test the fixed entry-score rule separately from the original signal comparison."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[7]))
from examples.research.duet.experience.duplication.delay.matched.routes import audit
from examples.research.duet.experience.duplication.delay.matched.signal import audit as signal

run, check = signal.run, audit.check
study, native = run.study, run.native
DATA = HERE/"data"
REGISTRATION = "a24276452fdac11a5261d959451776acf31d6855"
EMPTY = sha256(b"").hexdigest()
HEADER = (*audit.HEADER,"equal_rule","both_rule","intact","target")
SCOPE = ("Exploratory forecast fixed during the separate signal run, before opening its outcomes. "
         "Each intake founder counts once. Early losses are retained outside classification. "
         "The target is survival on both flattened fields. No significance test or filtering authority.")


def identity(panel):
    protocol = study.digest(HERE/"PLAN.md")
    check(protocol=="5867e721eee2aea4d239954a0acfb278c06a19c1c2c713aef21c01e8251ac870","forecast changed")
    result = signal.verify(panel)
    return dict(registration=REGISTRATION,protocol=protocol,signal_registration=result["registration"],
                inputs=result["sha256"],reader=study.digest(HERE/"audit.py"),
                decoder=study.digest(Path(audit.cells.__file__)),executor=study.digest(Path(__file__)))


def predictions(entry):
    active = entry["active"]
    if active==0:
        return None,None
    return tuple(int(20*entry[key]>=active) for key in ("same","both"))


def labeled(entry,parent):
    audit.validate(entry,parent,fresh=True)
    if not parent["active"]:
        check(all(entry[k]==0 for k in audit.COUNTS) and entry["agents_sha256"]==EMPTY,
              "early losses must not carry observations")
    equal, both = predictions(entry)
    return dict(entry, equal_rule=equal, both_rule=both,
                intact=int(bool(parent["normal_active"] and parent["novel_active"])),
                target=int(bool(parent["flat_active"] and parent["novelflat_active"])))


def rates(observed, predictor):
    def fraction(n,d):
        return n/d if d else None
    tp = fp = fn = tn = intact = 0
    misses, alarms = [], []
    for row in observed:
        pos = row[predictor] if predictor else 0
        yes = row["target"]
        tp += pos*yes
        fp += pos*(1-yes)
        tn += (1-pos)*(1-yes)
        fn += (1-pos)*yes
        intact += pos*row["intact"]
        if pos!=yes:
            (alarms if pos else misses).append({k:row[k] for k in ("seed","active","same","both")})
    return dict(tp=tp,fp=fp,tn=tn,fn=fn,sensitivity=fraction(tp,tp+fn),
                specificity=fraction(tn,tn+fp),accuracy=fraction(tp+tn,len(observed)),
                errors=fp+fn,predicted_also_intact=intact,misses=misses,false_alarms=alarms)


def assess(rows):
    observed = [r for r in rows if r["active"]]
    result = {k:rates(observed,k) for k in ("equal_rule","both_rule")}
    result["always_loss"] = rates(observed,None)
    rule = result["equal_rule"]
    pos, neg = rule["tp"]+rule["fn"], rule["tn"]+rule["fp"]
    if pos<4 or neg<8:
        verdict="insufficient"
    elif (5*rule["tp"]>=4*pos and 5*rule["tn"]>=4*neg
          and rule["errors"]<min(result[k]["errors"] for k in ("both_rule","always_loss"))):
        verdict="pilot passed"
    else:
        verdict="pilot missed"
    return dict(schema="duet.delay.forecast.v1",registration=REGISTRATION,assigned=len(rows),
                early_losses=len(rows)-len(observed),observed=len(observed),positive=pos,negative=neg,
                comparisons=result,verdict=verdict,scope=SCOPE,
                table_sha256=sha256(audit.run.table(rows,HEADER)).hexdigest())


def ordered(panel):
    return study.checked_table(panel/"intake-main.csv",run.assignments())


def verify(folder=DATA,panel=signal.DATA):
    frozen = identity(panel)
    check((folder/"forecast-inputs.json").read_bytes()==run.encoded(frozen),"forecast receipt changed")
    data = (folder/"forecast.csv").read_bytes()
    rows = []
    for row,p in zip(csv.DictReader(data.decode("ascii").splitlines(),strict=True),ordered(panel),strict=True):
        check(tuple(row)==HEADER and None not in row.values(),"invalid forecast row")
        entry = {k:row[k] if k in ("group","agents_sha256") else int(row[k]) for k in audit.HEADER}
        rows.append(labeled(entry,p))
    check(audit.run.table(rows,HEADER)==data, "noncanonical or altered labels or predictions")
    result = assess(rows)
    check((folder/"forecast.json").read_bytes()==run.encoded(result), "forecast summary changed")
    check(identity(panel)==frozen, "forecast sources changed")
    return result,rows


def replay(exe,folder,p):
    dest = folder/str(p["seed"])
    dest.mkdir()
    seed,field = p["seed"],p["field"]
    line = f'{seed} {field} 3 3 {run.a.ARMS.index("delay")}\n'
    with (dest/"out").open("xb") as out,(dest/"err").open("xb") as err:
        subprocess.run([exe,"frame"],input=line,text=True,cwd=dest,stdout=out,stderr=err,check=True)
    vals = list(map(int,(dest/"out").read_text().strip().split(",")))
    check(vals[0]==seed,"native seed mismatch")
    files = [dest/("frame"+suffix) for suffix in ("",".entry",".0",".1",".2",".3",".4",".memory")]
    actual = dict(zip(run.a.HEADER, [*study.key(p),*vals[1:],*map(study.digest,files)],strict=True))
    check(actual==p,"native row mismatch")
    return audit.measure(dest,p,fresh=True)


def produce(panel,dest,jobs):
    dest = dest.resolve()
    check(1<=jobs<=4 and not dest.is_relative_to(study.ROOT),"use private storage and 1-4 CPU workers")
    frozen = identity(panel)
    inputs = ordered(panel)
    dest.mkdir(parents=True,mode=0o700,exist_ok=False)
    native.save(dest/"forecast-inputs.json",run.encoded(frozen))
    active = [p for p in inputs if p["active"]]
    builds = {}
    for mode in study.MODES:
        path = dest/("work-"+mode)
        path.mkdir()
        builds[mode] = run.build(dest/"build","intake",mode),path
    records = {}
    start = time.monotonic()
    with ThreadPoolExecutor(jobs) as pool:
        pending = {pool.submit(replay,*builds[mode],p):(p["seed"],mode) for p in active for mode in builds}
        try:
            for n,job in enumerate(as_completed(pending),1):
                seed,mode = pending[job]
                entry = job.result()
                check(entry==records.get(seed,entry),"alternate disagreement")
                records[seed]=entry
                if n%8==0 or n==len(pending):
                    print(n,"/",len(pending),"verified entry replays",round(time.monotonic()-start,1),flush=True)
        except BaseException:
            for job in pending:
                job.cancel()
            raise
    check(identity(panel)==frozen,"forecast inputs changed")
    rows = []
    for p in inputs:
        if p["active"]:
            entry = records[p["seed"]]
        else:
            entry = dict(group="signal",seed=p["seed"],**dict.fromkeys(audit.COUNTS,0),agents_sha256=EMPTY)
        rows.append(labeled(entry,p))
    native.save(dest/"forecast.csv",audit.run.table(rows,HEADER))
    native.save(dest/"forecast.json",run.encoded(assess(rows)))
    verify(dest,panel)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--panel",type=Path,default=signal.DATA)
    cli.add_argument("--folder",type=Path,default=DATA)
    cli.add_argument("--replay",type=Path,metavar="FRESH_DIRECTORY")
    cli.add_argument("--jobs",type=int,choices=range(1,5),default=4)
    args = cli.parse_args()
    if args.replay:
        produce(args.panel,args.replay,args.jobs)
    else:
        print(json.dumps(verify(args.folder,args.panel)[0],sort_keys=True,separators=(",",":")))
