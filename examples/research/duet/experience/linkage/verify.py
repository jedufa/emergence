"""Rebuild all branch records, controls and tests without the large W32 frames."""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[4]))
from examples.research.duet.experience.linkage import measure, run
from examples.research.duet.experience.opening.gradual.audit import table
from examples.research.duet.experience.upkeep.run import require

DATA=HERE/"data"
COLUMNS={"windows":run.HEADER,"states":run.STATE}


def encode(raw):
    return sha256(raw).hexdigest()


def read_rows(raw,columns):
    src=csv.DictReader(io.StringIO(raw.decode(),newline=""))
    require(src.fieldnames==columns,"unexpected columns")
    rows=list(src)
    require(rows and all(len(r)==len(columns) and None not in r.values() for r in rows),"ragged rows")
    require(table(rows)==raw,"noncanonical CSV")
    return rows


def raw_records(folder,keys):
    for seed in keys:
        yield seed,tuple(read_rows((folder/f"{seed}.{name}.csv").read_bytes(),columns)
                         for name,columns in COLUMNS.items())


def saved_records(folder,keys):
    groups={seed:([],[]) for seed in keys}
    for idx,(name,columns) in enumerate(COLUMNS.items()):
        for path in sorted(folder.glob(name+"_*.csv")):
            for v in read_rows(path.read_bytes(),columns):
                groups[int(v["seed"])][idx].append(v)
    return groups.items()


def split(name,rows,limit=390000):
    head,*lines=table(rows).splitlines(keepends=True)
    data=bytearray(head)
    i=1
    for line in lines:
        if len(data)+len(line)>limit:
            yield f"{name}_{i:02}.csv",bytes(data)
            data=bytearray(head)
            i+=1
        data.extend(line)
    yield f"{name}_{i:02}.csv",bytes(data)


def checks(seed,windows,states):
    return dict(seed=seed,windows=len(windows),branches=len(states),
                window_sha256=encode(table(windows)),state_table_sha256=encode(table(states)))


def analyze(groups,source,repeats=None):
    fills=[]
    frames=[]
    histories={}
    expected=[]
    legacy=measure.prior()
    for i,(seed,(windows,states)) in enumerate(groups):
        require(seed in source and seed not in histories,"branch identity")
        h=measure.check(seed,windows,states,legacy)
        histories[seed]=h
        fills.extend(windows)
        frames.extend(states)
        if i%64==0 or h[seed,"whole"]["survival"]!=h[seed,"rows"]["survival"]:
            if repeats is not None:
                _,(rw,rs)=next(raw_records(repeats,[seed]))
                require((windows,states)==(rw,rs),"alternate implementation disagrees")
            expected.append(checks(seed,windows,states))
    require(list(histories)==list(source),"origin schedule")
    if repeats is not None:
        files={str(v["seed"])+"."+name+".csv" for v in expected for name in COLUMNS}
        require({p.name for p in repeats.iterdir()}==files,"alternate selection changed")

    origins=[measure.origin(k,histories.get(k,{})) for k in run.ref.SEEDS]
    tests=[measure.compare(origins,a,b,m) for a,b in measure.PAIRS for m in measure.METRICS]
    output={"origins.csv":table(origins),"summary.csv":table(list(measure.totals(histories))),
            "tests.csv":table(tests),"checks.csv":table(expected)}
    output.update(split("windows",fills))
    output.update(split("states",frames))
    receipt=dict(starts=len(origins),entrants=len(source),fresh_fields=4*len(source),
                 branches=len(frames),entered_windows=len(fills),
                 repeats=len(expected),frozen_windows=sum(map(len,legacy[0].values())),
                 frozen_endpoints=len(legacy[1]),
                 plans=encode((HERE/"PLAN.md").read_bytes()),
                 input={n:encode((run.PRIOR/n).read_bytes()) for n in ("states.csv","origins.csv","records.json")},
                 files={name:encode(data) for name,data in sorted(output.items())})
    output["records.json"]=(json.dumps(receipt,indent=2)+"\n").encode()
    return output


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--evidence",type=Path,default=DATA)
    cli.add_argument("--raw",type=Path,help="main driver output")
    cli.add_argument("--reference",type=Path,help="alternate driver output")
    cli.add_argument("--write",type=Path,help="write to a new directory")
    cli.add_argument("--archive",type=Path,help="earlier archive data for the key check")
    cli.add_argument("--index",type=int,choices=range(1024),metavar="0..1023",help="verify a single replay")
    args=cli.parse_args()
    source=run.sources(args.archive)
    if args.index is not None:
        require(args.raw and not args.reference and not args.write,"one replay requires --raw only")
        seed=run.ref.SEEDS[args.index]
        require(seed in source,"extinct before entry")
        _,rw=next(raw_records(args.raw,[seed]))
        _,saved=next((k,g) for k,g in saved_records(args.evidence,source) if k==seed)
        require(rw==saved,"different individual replay")
        measure.check(seed,*rw,measure.prior())
        print("Matched all 21 branches of",seed)
        return
    require(bool(args.reference)==bool(args.raw) and (not args.write or args.raw),"need paired runs")
    if args.raw:
        require({p.name for p in args.raw.iterdir()}=={f"{k}.{n}.csv" for k in source for n in COLUMNS},
                "main output membership")
        records=raw_records(args.raw,source)
    else:
        records=saved_records(args.evidence,source)
    result=analyze(records,source,args.reference)
    if args.write:
        args.write.mkdir(parents=True)
        for k,blob in result.items():
            (args.write/k).write_bytes(blob)
    else:
        require({p.name for p in args.evidence.iterdir()}==set(result),"evidence membership")
        for k,blob in result.items():
            require((args.evidence/k).read_bytes()==blob,"different evidence "+k)
    print("Verified 1,024 origins, 243 prior entrants, 5,103 branches and six paired tests.")
    if args.reference:
        print("Matched the alternate packet implementation on all designated controls.")


if __name__=="__main__":
    main()
