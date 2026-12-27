"""Reproduce the 96 historical uninterrupted trajectories and verify archived rows."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import tempfile

if __package__:
    from . import replay as r
else:
    import replay as r

ARCHIVE="c918f31bd98be68fd74c9375787eb4694690623f164bf010edfb2a3b1cd904b5"
REPEAT=8


def archived(path,keys):
    raw=path.read_bytes()
    if r.digest(raw)!=ARCHIVE:
        raise ValueError("expected original unbroken.csv, including the LF line endings")
    rows=raw.splitlines(keepends=True)
    if rows[0]!=r.block([r.HEADER]) or len(rows)!=96*44+1:
        raise ValueError("bad original headers or count")
    result=[]
    for i,(seed,sha) in enumerate(keys):
        selected=[line for line in rows[1+44*i:1+44*(i+1)]
                  if line.split(b",")[3].startswith((b"source",b"hard"))]
        block=b"".join(selected)
        r.validate(list(csv.reader(block.decode("ascii").splitlines())),seed)
        if r.digest(block)!=sha:
            raise ValueError(f"prior fingerprint mismatch at origin {i}")
        result.append(block)
    return result


def reproduce(target,keys,reference,jobs):
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)
        normal=r.build(path)
        other=r.build(path,True)

        def one(i):
            tape=path/f"world-{i}.bin"
            result=r.episode(normal,i,keys[i],tape)
            tape.unlink()
            if r.block(result[0])!=reference[i]:
                raise ValueError(f"origin {i} differs from archived windows")
            if i<REPEAT:
                alternate=r.episode(other,i,keys[i],tape)
                tape.unlink()
                if alternate!=result:
                    raise ValueError(f"origin {i} differs across independent builds")
            print("Matched origin",i,"and alternate build" if i<REPEAT else "",flush=True)
            return result
        with ThreadPoolExecutor(jobs) as pool:
            results=list(pool.map(one,range(len(keys))))
    r.save(target,results)
    (target/"alternate.csv").write_bytes(r.block([r.CHECKS,*[v[-1] for v in results[:REPEAT]]]))


def verify(target,keys,reference):
    if (target/"windows.csv").read_bytes()!=r.block([r.HEADER])+b"".join(reference):
        raise ValueError("replay windows do not match referenced file")

    def read(name,header):
        with (target/f"{name}.csv").open() as f:
            rows=list(csv.reader(f))
        if not rows or rows[0]!=header or any(len(row)!=len(header) for row in rows):
            raise ValueError(f"bad {name} rows")
        return rows[1:]

    checks=read("checks",r.CHECKS)
    if len(checks)!=96 or read("alternate",r.CHECKS)!=checks[:REPEAT]:
        raise ValueError("incomplete or inconsistent checks")
    firsts=read("firsts",["origin","seed",*r.FIRSTS])
    ledger=read("ledger",["origin","seed",*r.LEDGER])
    if len(ledger)!=29*96 or any(v[:2] not in [c[:2] for c in checks] for v in firsts):
        raise ValueError("incomplete state history")
    totals=[0,0,0,0]
    for i,((seed,sha),check) in enumerate(zip(keys,checks)):
        history=ledger[29*i:29*(i+1)]
        marks=[v[2:] for v in firsts if v[:2]==[str(i),str(seed)]]
        if (check[:3]!=[str(i),str(seed),sha] or check[-1]!=r.digest(r.block(marks))
                or [row[2] for row in history]!=["start",*r.STAGES]
                or any(row[:2]!=check[:2] for row in history)):
            raise ValueError(f"inconsistent records at origin {i}")
        if r.digest(r.block([v[2:] for v in history]))!=check[-2]:
            raise ValueError(f"ledger mismatch at origin {i}")
        r.reference(check)
        r.check_firsts(marks,int(history[-1][3]))
        totals[0]+=int(history[-1][4])>0
        totals[1]+=int(history[-1][3])
        totals[2]+=sum(int(row[5]) for row in history)
        totals[3]+=sum(int(row[6]) for row in history)
    print("All 2,688 archived rows match. Alternate builds matched for indices 0 to 7.")
    print("Surviving origins, completed ticks, births, deaths",*totals)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path,help="original unbroken.csv")
    cli.add_argument("output",type=Path,help="new output folder")
    cli.add_argument("--jobs",type=int,choices=[1,2],default=2)
    cli.add_argument("--check",action="store_true",help="compare existing files without simulating")
    args=cli.parse_args()
    keys=r.origins()
    reference=archived(args.archive,keys)
    if not args.check:
        reproduce(args.output,keys,reference,args.jobs)
    verify(args.output,keys,reference)
