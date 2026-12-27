"""Verify one public Git snapshot, the 34 archival protocol copies and optional history."""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
BASE="760923bb782592650a0a14f12027a8f71da6c558"
PREFIX=HERE.relative_to(ROOT).as_posix()+"/"
EARLIER={
    "aedd97807":"opening/gradual/README.md",
    "e3a9d59e3":"opening/gradual/README.md",
    "eee82c1f3":"filters/inheritance/outputs/run.py",
    **{c:"CONTINUATION_PROTOCOLS.csv" for c in ("9f824ff30","bed3e7873","c4cccd1b2","e5425852c")},
}


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT)


def read(proc,ref):
    proc.stdin.write(ref.encode()+b"\n")
    proc.stdin.flush()
    header=proc.stdout.readline().split()
    if len(header)!=3 or header[1]!=b"blob":
        raise ValueError(f"unavailable blob {ref}")
    body=proc.stdout.read(int(header[2]))
    if proc.stdout.read(1)!=b"\n":
        raise ValueError("incomplete Git response")
    return body


def check(commit,proc,cache):
    entries={}
    for line in git("ls-tree","-rz",commit).decode().split("\0"):
        if line:
            meta,path=line.split("\t",1)
            entries[path]=meta.split()[-1]
    manifest=json.loads(read(proc,entries.pop("SOURCE_MANIFEST.json")))["files"]
    if sorted(entries)!=[x["path"] for x in manifest]:
        raise ValueError(f"membership at {commit}")
    errors=[]
    for item in manifest:
        name=item["path"]
        key=entries[name]
        if key not in cache:
            body=read(proc,key)
            cache[key]=(sha256(body).hexdigest(),len(body))
        if cache[key]!=(item["sha256"],item["bytes"]):
            errors.append(name)
    return errors


def prior_inventory(tip,proc,artifacts):
    """Match the historical file list against its own revision, before this study."""
    earlier=json.loads(read(proc,tip+":"+PREFIX+"HANDOFF_INVENTORY.json"))
    commit=earlier["source_commit"]
    subprocess.run(["git","merge-base","--is-ancestor",commit,tip],cwd=ROOT,check=True)
    records=earlier["files"]
    packages=earlier["artifacts"]
    if len(records)!=904 or len({r["path"] for r in records})!=904:
        raise ValueError("earlier source inventory")
    for item in records:
        name=item["path"]
        blob=read(proc,commit+":"+name)
        if len(blob)!=item["bytes"] or sha256(blob).hexdigest()!=item["sha256"]:
            raise ValueError("earlier source "+name)
    if len(packages)!=21 or len({r["name"] for r in packages})!=21:
        raise ValueError("earlier artifact inventory")
    print("Matched all 904 earlier Git objects to",commit)
    if artifacts is None:
        return
    for item in packages:
        name=item["name"]
        if Path(name).name!=name:
            raise ValueError("expected a plain filename")
        f=artifacts/name
        digest=sha256()
        with f.open("rb") as src:
            for chunk in iter(lambda:src.read(1024*1024),b""):
                digest.update(chunk)
        if f.stat().st_size!=item["bytes"] or digest.hexdigest()!=item["sha256"]:
            raise ValueError("earlier artifact "+name)
    print("Verified 21 earlier artifacts by size and SHA-256.")


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--history",action="store_true")
    arg.add_argument("--artifacts",type=Path,help="optional folder containing the 21 earlier files")
    args=arg.parse_args()
    tip=git("rev-parse","HEAD").decode().strip()
    commits=git("rev-list","--reverse",BASE+".."+tip).decode().splitlines() if args.history else [tip]
    cache={}
    exceptions={}
    with subprocess.Popen(["git","cat-file","--batch"],cwd=ROOT,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        try:
            for c in commits:
                errors=check(c,proc,cache)
                if errors:
                    if c==tip or c[:9] not in EARLIER or errors!=[PREFIX+EARLIER[c[:9]]]:
                        raise ValueError(f"content at {c} {errors}")
                    exceptions[c[:9]]=errors[0][len(PREFIX):]
                    print("Recorded earlier discrepancy",c,errors[0])
            if not commits or (args.history and exceptions!=EARLIER):
                raise ValueError("unexpected branch history")
            table=read(proc,tip+":"+PREFIX+"CONTINUATION_PROTOCOLS.csv")
            records=list(csv.DictReader(io.StringIO(table.decode())))
            if len(records)!=34 or len({r["protocol"] for r in records})!=34:
                raise ValueError("protocol inventory")
            for r in records:
                name=PREFIX+r["protocol"]
                earlier=r["public_commit"]
                subprocess.run(["git","merge-base","--is-ancestor",earlier,tip],cwd=ROOT,check=True)
                first=read(proc,earlier+":"+name)
                date=git("show","-s","--format=%cI",earlier).decode().strip()
                if not (date==r["public_time"] and first==read(proc,tip+":"+name)
                        and sha256(first).hexdigest()==r["current_sha256"]==r["snapshot_sha256"]):
                    raise ValueError("public snapshot "+name)
            prior_inventory(tip,proc,args.artifacts)
        finally:
            proc.stdin.close()
    if proc.returncode:
        raise ValueError("git cat-file failed")
    print("Verified tip",tip,"and all 34 public protocol copies.")
    print("Commits checked",len(commits),"distinct blobs",len(cache),"earlier exceptions",len(exceptions))


if __name__=="__main__":
    main()
