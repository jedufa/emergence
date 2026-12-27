"""Check the continuation's retained observations without running a large campaign."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
I=HERE/"filters/inheritance"
L=HERE/"opening/gradual"
P=HERE/"headroom/from_birth"
O=HERE/"origin_link"
X=I/"outputs"


def check_files():
    # The release manifest is regenerated after staging, so no dependency
    # on local Git metadata, an external service or a writable source tree.
    manifest=json.loads((ROOT/"SOURCE_MANIFEST.json").read_text())
    prefix=HERE.relative_to(ROOT).as_posix()+"/"
    rows=[v for v in manifest["files"] if v["path"].startswith(prefix)]
    if not rows:
        raise ValueError("empty research manifest")
    for item in rows:
        data=(ROOT/item["path"]).read_bytes()
        if sha256(data).hexdigest()!=item["sha256"] or len(data)!=item["bytes"]:
            raise ValueError("changed file "+item["path"])
    print("Verified",len(rows),"manifest entries in the experience studies.",flush=True)
    with (HERE/"CONTINUATION_PROTOCOLS.csv").open(newline="") as src:
        plans=list(csv.DictReader(src))
    if len({r["protocol"] for r in plans})!=len(plans) or len(plans)!=34:
        raise ValueError("protocol inventory")
    for record in plans:
        content=(HERE/record["protocol"]).read_bytes()
        if sha256(content).hexdigest()!=record["current_sha256"] or record["snapshot_sha256"]!=record["current_sha256"]:
            raise ValueError("protocol drift "+record["protocol"])
    print("Verified all",len(plans),"protocol checksums.",flush=True)


def run(label,*args,verbose=False):
    p=subprocess.run([sys.executable,"-BS",*args],cwd=ROOT,text=True,
                     stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if p.returncode or verbose:
        print(p.stdout,end="")
    p.check_returncode()
    print("Passed",label,flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verbose",action="store_true")
    cli.add_argument("--archive",type=Path,help="earlier archive's extracted data directory")
    cli.add_argument("--replay",action="store_true",help="also compile and replay selected histories")
    opts=cli.parse_args()
    check_files()
    tests=[
        ("independent origins",O/"independent/verify.py"),
        ("inherited strands",O/"no_new/verify.py"),
        ("no-new-mutation seeds",O/"no_new/origins.py"),
        ("paired memory census",O/"no_new/census/verify.py"),
        ("older readings in intact histories",O/"no_new/census/older/verify.py"),
        ("partial output substitutions",X/"verify.py"),
        ("exceptional wiring",X/"exceptions/verify.py"),
        ("fourth input restoration",X/"restore/verify.py"),
        ("older inputs",X/"older/verify.py"),
        ("conditional older inputs",X/"older/ties/verify.py"),
        ("edit and mutation panels",I/"verify.py"),
        ("independent follow-up",I/"resilience.py",I/"resilience"),
        ("frozen variation census",I/"resilience_audit/verify.py"),
        ("second mutation",I/"later.py",I/"later"),
        ("switch dates",I/"timing.py",I/"timing"),
        ("paid seven",P/"analyze.py",P/"seven","--check"),
        ("paid five",P/"analyze.py",P/"five","--check","--lag","5"),
        ("paid examples",P/"check_examples.py"),
        ("paid repeat",P/"repeat/panel.py"),
        ("paid forecast",P/"forecast/audit.py"),
        ("opening pilot",L/"audit.py"),
        ("opening repeat",L/"audit.py","--repeat"),
        ("wider radius",L/"radius_audit.py"),
        ("withdrawal",L/"withdraw.py"),
        ("closure dates",L/"cutoff.py"),
        ("local paired starts",L/"fresh/verify.py"),
        ("matched entrants",L/"fresh/matched.py"),
    ]
    for label,*parts in tests:
        run(label,*parts,verbose=opts.verbose)
    modules=["filters.inheritance.test_followups","headroom.from_birth.repeat.test_panel",
             "filters.inheritance.outputs.test_outputs","filters.inheritance.outputs.older.test_older",
             "filters.inheritance.outputs.older.ties.test_ties",
             "filters.inheritance.outputs.restore.test_restore","headroom.from_birth.forecast.test_forecast",
             "origin_link.independent.test_independent","origin_link.no_new.test_no_new"]
    run("regression tests","-m","unittest",*("examples.research.duet.experience."+x for x in modules),
        verbose=opts.verbose)
    with tempfile.TemporaryDirectory() as work:
        page=Path(work)/"recovery.html"
        run("timeline generation",I/"viewer.py",page,verbose=opts.verbose)
        run("timeline reproducibility",I/"viewer.py",page,"--check",verbose=opts.verbose)
        print("Timeline SHA-256",sha256(page.read_bytes()).hexdigest())
    if opts.archive:
        archive=opts.archive.resolve()
        run("historical comparison and screens",I/"verify.py","--archive",archive,verbose=opts.verbose)
        run("earlier seed sets",O/"independent/origins.py",archive,verbose=opts.verbose)
        run("frozen panel seed sets",O/"no_new/origins.py",archive,verbose=opts.verbose)
        run("paid key sets",P/"repeat/panel.py","--archive",archive,verbose=opts.verbose)
    if opts.replay:
        run("original recording checks",I/"verify.py","--replay",verbose=opts.verbose)
        run("alternate birth and undo",I/"alternative/replay.py",verbose=opts.verbose)
        for index in ("0","9"):
            run("independent replay "+index,O/"independent/replay.py","--index",index,verbose=opts.verbose)
    print("All requested continuation checks passed.")


if __name__=="__main__":
    main()
