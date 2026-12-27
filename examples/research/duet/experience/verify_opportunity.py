"""Rebuild the W32 opportunity-series results from the evidence archive."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zlib

HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[3]))
from examples.research.duet.experience.assembly import analyze as assembly, linkage, active, replay as assembly_case
from examples.research.duet.experience.cockpit import replay as viewer
from examples.research.duet.experience.families import analyze as families, identity
from examples.research.duet.experience.gate import analyze as gate, reciprocal
from examples.research.duet.experience.headroom import analyze as headroom, toll
from examples.research.duet.experience.opening import analyze as opening, long_analysis, local, closure
from examples.research.duet.experience.priority import analyze as priority
from examples.research.duet.experience.origin_link import (
    replay, all_births, analyze as stress, earlier, history, cohort, other,
    allocate, persistence, validation, behavior, motors, forecast, swap)
from examples.research.duet.experience.filters import analyze as filters, fields, exchange, vote, joint, withdraw
from examples.research.duet.experience.upkeep.analyze import require


# Rows in different conditions on the same origin count as histories, never as
# independent trials. Omit alternative futures, perturbations and control replays.
PANELS={
    "opening":(256,1536), "opening/fresh":(256,1024), "opening/local":(96,384),
    "opening/closure":(96,96), "assembly":(256,2304), "assembly/components.csv":(256,768),
    "assembly/linkage":(256,1792), "assembly/linkage/active":(256,512),
    "gate":(40,320), "timing":(64,256), "priority":(40,160), "parity":(256,2048),
    "headroom":(48,192), "headroom/register":(24,72),
    "origin_link/validation":(256,256), "origin_link/forecast":(512,512)}


def manifest(root):
    return {f.relative_to(root).as_posix():sha256(f.read_bytes()).hexdigest()
            for f in sorted(root.rglob("*")) if f.is_file()}


def totals(root):
    seen=set()
    table=[]
    for name,(expected,count) in PANELS.items():
        path=root/name
        if not name.endswith(".csv"):
            path=path/"panel.csv"
        seeds=set()
        c=dict(histories=0,ticks=0,decisions=0,births=0)
        with path.open(newline="") as src:
            for row in csv.DictReader(src):
                if row["phase"] not in ("source","hard"):
                    continue
                seeds.add(int(row["seed"]))
                c["histories"]+=row["phase"]=="source" and row["part"]=="1"
                for k in ("ticks","decisions","births"):
                    c[k]+=int(row[k])
        require(len(seeds)==expected and c["histories"]==count,"panel size "+name)
        table.append(dict(panel=name,seeds=len(seeds),added_seeds=len(seeds-seen),**c))
        seen.update(seeds)
    require(len(seen)==2296,"seed overlap")
    return dict(panels=table,unique_seeds=len(seen),**{k:sum(r[k] for r in table) for k in c})


def receipt(root):
    return dict(counts=totals(root),sha256=manifest(root))


def restore(link,solo,raw):
    raw.mkdir()
    for name in ("ledger.csv","path.csv","family.csv","witness.csv"):
        shutil.copyfile(solo/name,raw/name)
    for name in ("states.bin","events.bin"):
        (raw/name).write_bytes(zlib.decompress((link/"raw"/(name+".z")).read_bytes()))


def audit_origin(root,tmp):
    link=root/"origin_link"
    panel=root/"opening/fresh/panel.csv"
    solo=root/"opening/fresh/shared/solo"
    cases=link/"cohort/cases"
    raw=tmp/"recording"
    restore(link,solo,raw)
    replay.audit(raw,tmp)
    for name in ("res","diff"):
        require(manifest(tmp/name)==manifest(link/name),"circuit analysis mismatch")
    history.analyze(solo,link/"history",tmp/"results.csv")
    require((tmp/"results.csv").read_bytes()==(link/"history/results.csv").read_bytes(),
            "historical interventions")
    for folder,fn,args in (
        ("earlier/res",earlier.analyze,[raw]),("stats",stress.analyze,[link,solo]),
        ("cohort/res",cohort.analyze,[panel,cases,solo]),
        ("other/res",other.analyze,[panel,cases,link/"other"]),
        ("assignment/res",allocate.analyze,[panel,link/"assignment"]),
        ("calendar/res",persistence.analyze,[panel,link/"assignment",link/"calendar"]),
        ("motors/res",motors.analyze,[panel,cases,link/"motors"]),
        ("validation/res",validation.analyze,[link/"validation"]),
        ("behavior/res",behavior.analyze,[behavior.origins(panel,False),link/"behavior"]),
        ("behavior_new/res",behavior.analyze,[behavior.origins(link/"validation/panel.csv",True),link/"behavior_new"]),
        ("swap/res",swap.analyze,[link]),("all",all_births.analyze,[raw]),("forecast/res",forecast.analyze,[link/"forecast"])):
        check(tmp,link,folder,fn,args)
    filters.verify(root/"filters")
    fields.verify(root/"filters/fields")
    exchange.verify(root/"filters/exchange")
    vote.verify(root/"filters/vote")
    joint.verify(root/"filters/joint")
    withdraw.verify(root/"filters/withdraw")
    print("Verified the independent response calculation, transmission histories and intervention series.",flush=True)


def check(tmp,root,folder,fn,args):
    out=tmp/folder
    fn(*args,out)
    require(manifest(out)==manifest(root/folder) and bool(manifest(out)),"different tables "+folder)
    print("Verified",folder,flush=True)


def audit_panels(root,tmp):
    start=root/"opening"
    opening.verify(start)
    long_analysis.verify(start/"fresh")
    long_analysis.verify(start/"local",study=local)
    closure.verify(start)
    viewer.verify(root/"cockpit",start/"panel.csv")
    viewer.render(root/"cockpit",tmp/"rebuilt.html")
    packaged=root.parent/"Emergence_Two_Beginnings.html"
    if packaged.exists():
        require(packaged.read_bytes()==(tmp/"rebuilt.html").read_bytes(),"changed HTML")
    print("Verified founder histories, both recordings and viewer.",flush=True)
    a=root/"assembly"
    assembly.verify(a)
    linkage.verify(a/"linkage")
    active.verify(a/"linkage/active")
    assembly_case.verify(a)
    for name,fn,args in (
        ("families",families.analyze,[start/"panel.csv",root/"families/data"]),
        ("parity",identity.analyze,[root/"parity"]),
        ("futures",reciprocal.analyze,[root/"futures/panel.csv"]),
        ("gate",gate.analyze,[root/"gate/panel.csv"]),
        ("timing",lambda panel,out:gate.analyze(panel,out,timing=True),[root/"timing/panel.csv"]),
        ("priority",priority.analyze,[root/"priority",root/"gate"])):
        check(tmp,root,name+"/res",fn,args)
    headroom.verify(root/"headroom")
    toll.verify(root/"headroom/toll")
    print("Verified the capacity and age-specific tests.",flush=True)


def verify(root):
    want=json.loads((HERE/"OPPORTUNITY_MEASUREMENTS.json").read_text())
    require(receipt(root)==want,"data hashes or counts do not match")
    print("Verified data fingerprints and unbranched history counts.",flush=True)
    with tempfile.TemporaryDirectory() as work:
        tmp=Path(work)
        audit_panels(root,tmp)
        audit_origin(root,tmp)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    verify(cli.parse_args().data)
