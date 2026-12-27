"""Verify retained inheritance evidence. Optional CPU replays and archive checks are independent."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[5]
if not __package__:
    sys.path.insert(0, str(REPO))
from examples.research.duet.experience.filters.inheritance import (
    confirm, first_birth, followup, records, run, screen, streams, unedited)
from examples.research.duet.experience.origin_link.trace import require


def invoke(script, *args, stdout=None):
    # Separate interpreters keep study-specific trace settings isolated.
    print("Checking", script, flush=True)
    subprocess.run([sys.executable, "-BS", HERE/script, *args],
                   cwd=REPO, check=True, stdout=stdout)


def receipts():
    """Link four selected histories to the main experiments and to one another."""
    def receipt(group):
        return json.loads((HERE/group/"receipt.json").read_text())

    control = receipt("check")
    with (HERE/"data/traces.csv").open(newline="") as src:
        reader = csv.reader(src)
        require(next(reader)==control["columns"], "trace columns")
        require([v for v in reader if v[:2]==[str(screen.SEED),"IR"]]==control["records"],
                "different original-field observations")

    frames = records.read(HERE/"detour/censuses.csv")
    pair = receipt("ancestry")
    require([(r["field"],r["mode"]) for r in pair]==[(4216032844,"I64"),(4216043781,"n64")],
            "dose selection")
    for item in pair:
        key = str(item["field"])
        ref = [r for r in frames if r["field"]==r["next"]==key and r["mode"]==item["mode"]
               and r["arm"]=="0"]
        require([r["sha256"] for r in ref]==[item["hashes"][f"census{i}"] for i in range(1,5)],
                "changed dose snapshots")

    h = receipt("history")
    birth = h["birth"]
    require(birth["child"]==171459 and birth["completed"]==57601
            and birth["changes"]==[[1,screen.INDEX["edge",3,0],0,1]], "different connection")
    pivot = dict(entry_copies=birth["donors"])
    for name,key in (("before","inherited"),("after","newborn")):
        material = birth[key]
        pivot[name] = dict(taps=material["taps"], gains=material["gains"],
                           strands=[sha256(bytes(x+3 for x in side)).hexdigest()
                                    for side in material["alleles"]])
    require(all(v["pivotal_birth"]==pivot for v in pair), "birth material disagrees across histories")
    fresh = [x for x in records.read(HERE/"data/unedited.csv")[4:] if x["arm"]=="intact"]
    survivors = [x for x in fresh if int(x["live"])]
    require(h["intact_successes"]==len(survivors) and h["intact_failures"]==len(fresh)-len(survivors),
            "different intact counts")
    selected = survivors[0]
    block = (HERE/"history/challenge.csv").read_bytes().split(b"\n",1)[1]
    require(int(selected["field"])==h["field"] and selected["windows"]==h["windows_sha256"]
            ==sha256(block).hexdigest() and selected["sha256"]==h["endpoint_sha256"]
            ==h["sha256"]["census4"], "different historical example")
    for hashes in (control["files"],h["sha256"],*(v["hashes"] for v in pair)):
        require(hashes["source"]==screen.SOURCE and hashes["prefix"]==run.PREFIX,
                "different opening or source")
    timeline = records.read(HERE/"history/timeline.csv")
    require([int(r["tick"]) for r in timeline]==sorted({*range(57600,72001,300),57601,
            *h["completed"].values()}) and min(int(r["live"]) for r in timeline)==h["minimum_live"],
            "timeline coverage")
    last = timeline[-1]
    episode, = (r for r in records.read(HERE/"birth/episodes.csv")
                if r["field"]==selected["field"] and r["arm"]=="intact")
    require(episode["older"]==last["older_any"] and all(episode[k]==last[k] for k in
            ("live","births","copy0","copy1","continuous")), "different historical endpoint")


def field_keys(archive):
    seen = set(run.FIELDS)
    seen.update(int(r["seed"]) for r in records.read(HERE/"transport.csv"))
    for name in ("dose","other","exception","detour"):
        for r in records.read(HERE/name/"episodes.csv"):
            seen.update(int(r[k]) for k in ("seed","field","next") if k in r)
    if archive:
        receipt = json.loads((HERE.parents[1]/"OPPORTUNITY_MEASUREMENTS.json").read_text())
        old = set()
        for p in receipt["counts"]["panels"]:
            name = p["panel"]
            if not name.endswith(".csv"):
                name += "/panel.csv"
            path = archive/name
            require(sha256(path.read_bytes()).hexdigest()==receipt["sha256"][name], name)
            with path.open(newline="") as f:
                old.update(int(r["seed"]) for r in csv.DictReader(f) if r["phase"] in ("source","hard"))
        require(len(old)==2296, "archive key count")
        seen.update(old)
    for keys, n in ((unedited.FIELDS,512),(first_birth.NEW,256),(confirm.KEYS,512),(streams.KEYS,1024)):
        require(len(keys)==len(set(keys))==n and seen.isdisjoint(keys), "repeated field key")
        seen.update(keys)


def inventories():
    carriers = [x for x in records.read(HERE/"data/entry.csv") if x["kind"]!="other"]
    doses = records.read(HERE/"data/doses.csv")
    require(len(carriers)==192 and [(x["uid"],x["kind"],x["mode"]) for x in doses]==
            [(x["uid"],x["kind"],m) for x in carriers for m in screen.MODES], "encoding list")
    probes = records.read(HERE/"data/probes.csv")
    sizes = dict(grid=len(screen.MATURE),stress=len(screen.STRESS),early=len(screen.EARLY),entry=1)
    require([(x["uid"],x["mode"],x["group"],int(x["probes"])) for x in probes]==
            [(x["uid"],x["mode"],g,n) for x in doses if int(x["feasible"]) for g,n in sizes.items()],
            "probe coverage")
    small = records.read(HERE/"small/carriers.csv")
    totals = records.read(HERE/"small/classes.csv")
    require([x["uid"] for x in small]==[x["uid"] for x in carriers for _ in range(2)]
            and len(totals)==32 and not records.read(HERE/"small/matches.csv")
            and all(int(x["matched"])==0 for x in small+totals)
            and sum(int(x["tried"]) for x in small)==sum(int(x["tried"]) for x in totals)==7303614,
            "small-edit coverage")


def compact(archive):
    invoke("test_inheritance.py")
    field_keys(archive)
    inventories()
    receipts()
    invoke("analyze.py", *(["--archive",archive] if archive else []))
    for group in ("dose","other"):
        invoke("followup.py",group,HERE/group)
    invoke("post.py",HERE/"exception")
    invoke("post.py",HERE/"shadow","--shadow")
    def restored(panel):
        return [r for r in records.read(HERE/panel/"windows.csv") if r["kind"]=="marks"]
    require(restored("exception")==restored("shadow"), "restored control changed")
    for name in ("panel","revisit","failure"):
        invoke(f"coordinates/{name}.py")
    for script, table in (("detour","detour"), ("unedited","data/unedited.csv"),
                          ("split","data/split.csv"), ("rare","rare"),
                          ("first_birth","birth"), ("confirm","confirm"), ("streams","streams")):
        invoke(script+".py",HERE/table)
    # The zero-mask control deliberately repeats one confirmation field.
    old, = (r for r in records.read(HERE/"confirm/episodes_0.csv")
            if int(r["field"])==streams.CONTROL and r["arm"]=="intact")
    zero = records.read(HERE/"streams/controls.csv")[4]
    require(zero["mask"]=="0" and zero["changed"]=="0" and zero["eligible"]==old["matched"]
            and all(zero[k]==v for k,v in old.items() if k not in ("trace","matched","modified")),
            "zero mask disagrees with confirmation")


def screens(source, work):
    invoke("small/scan.py",source)
    invoke("screen.py",source,work/"screen")
    for name in ("entry.csv","doses.csv","probes.csv"):
        require((work/"screen"/name).read_bytes()==(HERE/"data"/name).read_bytes(), name)


def historical(archive, work):
    with (work/"transport.csv").open("xb") as out:
        invoke("transport.py",archive,stdout=out)
    require((work/"transport.csv").read_bytes()==(HERE/"transport.csv").read_bytes(),"transport")
    followup.prepare(archive,work/"other")
    require((work/"other/other_edits.csv").read_bytes()==(HERE/"data/other_edits.csv").read_bytes(),
            "other population edits")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive",type=Path,help="earlier evidence ZIP's extracted data directory")
    choice = cli.add_mutually_exclusive_group()
    choice.add_argument("--replay",action="store_true",help="simulate four selected histories from zero")
    choice.add_argument("--recordings",type=Path,help="existing check, ancestry and history recordings")
    choice.add_argument("--source",type=Path,help="existing rank-7 source or .z for the two static screens")
    args = cli.parse_args()
    archive = args.archive.resolve() if args.archive else None
    compact(archive)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp).resolve()
        source = args.source.resolve() if args.source else None
        if archive:
            historical(archive,work)
            source = source or archive/"origin_link/forecast/snapshots/4082144908.source.z"
        if args.replay or args.recordings:
            root = args.recordings.resolve() if args.recordings else work
            for group in ("check","ancestry","history"):
                script = "replay" if group=="history" else "verify"
                # Each default replay checks its receipt inside its own temporary
                # directory. Only the history frame feeds the two screens below.
                # Never remove or rewrite externally supplied recordings.
                if args.recordings:
                    invoke(f"{group}/{script}.py","--check",root/group)
                elif group=="history":
                    invoke(f"{group}/{script}.py","--out",root/group)
                else:
                    invoke(f"{group}/{script}.py")
            source = root/"history/source"
        if source:
            screens(source,work)
    print("Inheritance evidence verified for the requested scope.")


if __name__=="__main__":
    main()
