"""Audit the measured W32 series and independently regenerate its tables with stdlib Python."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[3]))
from examples.research.duet.experience.aperiodic.verify import verify as calendars
from examples.research.duet.experience.prospective.verify import verify as families
from examples.research.duet.experience.prospective.vacancy import verify as vacancy
from examples.research.duet.experience.joint import analyze as joint
from examples.research.duet.experience.native_return import context,survivor
from examples.research.duet.experience.cycles import replay as cycle_case
from examples.research.duet.experience.microscope import extract, build_viewer
from examples.research.duet.experience.upkeep import analyze as a
from examples.research.duet.experience.carry import analyze as carry
from examples.research.duet.experience.carry_fresh import analyze as fresh
from examples.research.duet.experience.dormant import study as dormant
from examples.research.duet.experience.random_pair import analyze as pair
from examples.research.duet.experience.opportunity import analyze as opp
from examples.research.duet.experience.return_path import study as returning
from examples.research.duet.experience.native_return import analyze as native
from examples.research.duet.experience.cycles import analyze as cycles
from examples.research.duet.experience.fertility import analyze as fertility
from examples.research.duet.experience.thrift import replay as thrift


def manifest(root):
    return {f.relative_to(root).as_posix():sha256(f.read_bytes()).hexdigest()
            for f in sorted(root.rglob("*")) if f.is_file()}


def same(out, ref):
    actual,expected = manifest(out),manifest(ref)
    a.require(actual==expected and bool(expected),"changed tables in "+str(ref))


def intact_totals(root):
    """Count work in the three fresh decision panels, excluding every fork and replay."""
    seen = set()
    totals = [0, 0, 0]
    for name, origins, arms in (("fertility_fresh",96,2),("carry_fresh",64,2),("joint",40,4)):
        seeds, histories = set(), set()
        with (root/name/"panel.csv").open(newline="") as src:
            for row in csv.DictReader(src):
                if row["phase"] not in ("source","hard"):
                    continue
                seeds.add(row["seed"])
                histories.add((row["seed"], row.get("condition", row["arm"])))
                for i, key in enumerate(("ticks","decisions","births")):
                    totals[i] += int(row[key])
        a.require(len(seeds)==origins and len(histories)==origins*arms and seen.isdisjoint(seeds),
                  "fresh panels reused a seed or omitted an arm")
        seen.update(seeds)
    a.require(totals == [30844868, 14834721684, 94373543], "intact workload changed")
    print("Three fresh panels, intact ticks, decisions and births:", *totals, flush=True)


def verify(root):
    costs = root/"upkeep/panel.csv"
    random = root/"random_pair/panel.csv"
    intact_totals(root)
    j = root/"joint"
    joint.check_direct(j/"panel.csv", j/"forward.csv", j/"reverse.csv")
    print("Verified both alternate charge builds against the four-way panel.", flush=True)
    calendars(root/"aperiodic")
    families(root/"prospective")
    vacancy(root/"vacancy")
    print("Verified calendar, controller transfers, birth interventions and pedigrees.",flush=True)
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        for folder,fn,args in (
                ("joint",joint.analyze,[root/"joint/panel.csv"]),
                ("upkeep",a.analyze,[costs]),
                ("carry",carry.analyze,[root/"carry/panel.csv",costs]),
                ("dormant",dormant.analyze,[root/"dormant/panel.csv",costs]),
                ("carry_fresh",fresh.analyze,[root/"carry_fresh/panel.csv"]),
                ("random_pair",pair.analyze,[random]),
                ("opportunity",opp.analyze,[root/"opportunity/panel.csv",random]),
                ("fertility",fertility.analyze,[root/"fertility"]),
                ("fertility_fresh",fertility.fresh,[root/"fertility_fresh"]),
                ("native_return",native.analyze,[root/"native_return"]),
                ("cycles",cycles.analyze,[root/"cycles"])):
            out = tmp/folder
            index = fn(*args,out)
            same(out,root/folder/"res")
            if folder=="cycles" and index is not None:
                cycles.check_one(root/folder,index)
                cycle_case.check(root/folder/"solo")
            print("Recomputed",folder,flush=True)
        n = root/"native_return"
        survivor.analyze(n,tmp/"inherited")
        same(tmp/"inherited",n/"assays")
        context.analyze(n/"details",tmp/"context")
        same(tmp/"context",n/"context")
        native.check(n/"direct"/native.r.name(native.r.KEYS[0]))
        ref = root/"random_pair/direct.csv"
        select = str(returning.r.SEED)
        rows = [r for r in returning.r.read(random)[1:] if r[5:7]==[select,"near"] and r[7] in ("source","hard")]
        a.require(returning.r.read(ref)==[pair.HEADER,*rows],"direct random path")
        returning.analyze(root/"return_path",tmp/"return",ref)
        same(tmp/"return",root/"return_path/res")
        p = root/"thrift"
        data,summary,choices = thrift.results(p,costs)
        for file in ("world.raw","census.raw","decision.raw"):
            a.require((p/"direct"/file).read_bytes()==(p/file).read_bytes(),"alternate debit")
        for file,records in (("choices",choices),("milestones",summary),("maps",thrift.maps(p))):
            dest = tmp/(file+".csv")
            a.write(dest,records)
            a.require(dest.read_bytes()==(p/dest.name).read_bytes(),"decision table "+file)
        viewer = root.parent/"Emergence_Memory_Microscope.html"
        clip = root/"microscope"
        extract.check(clip,p/"world.raw")
        build_viewer.build(clip,p/"decision.raw",tmp/viewer.name)
        if viewer.exists():
            a.require((tmp/viewer.name).read_bytes()==viewer.read_bytes(),"viewer differs from measurements")
        print("Verified replays, alternative builds, ledgers, all movement frames and action scores.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    args = cli.parse_args()
    expected = json.loads((HERE/"PAID_MEASUREMENTS.json").read_text())
    actual = manifest(args.data)
    if actual!=expected:
        changed = [k for k in sorted(actual.keys() | expected.keys()) if actual.get(k)!=expected.get(k)]
        raise ValueError(f"Different or missing evidence in {changed[:10]}")
    print("Verified",len(actual),"archived measurements and summaries.",flush=True)
    verify(args.data)


if __name__=="__main__":
    main()
