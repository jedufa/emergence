"""Check the evidence archive and recompute paired results without running worlds."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent


def compare(actual,expected):
    if actual!=expected.read_bytes():
        raise ValueError(f"mismatch in {expected.name}")


def check_zero_ticks(file):
    with file.open() as f:
        reader=csv.DictReader(f)
        required={"ticks","births","breeders","mutations"}
        if not required<=set(reader.fieldnames or []):
            raise ValueError(f"missing time or demographic fields in {file.name}")
        count=0
        for n,r in enumerate(reader,2):
            if int(r["ticks"])==0:
                if any(int(r[k]) for k in ("births","breeders","mutations")):
                    raise ValueError(f"events in empty interval {file.name} row {n}")
                count+=1
        return count


def check_updates(file):
    """Count exactly one update for each surviving agent, none for a newborn."""
    previous={}
    warm=None
    with file.open() as f:
        for i,row in enumerate(csv.DictReader(f),2):
            seed=int(row["seed"])
            stage=row["stage"]
            if stage.startswith("source"):
                initial=previous.get((seed,"source"),256)
                previous[seed,"source"]=int(row["alive"])
            elif stage.endswith("_start"):
                initial=256 if previous[seed,"source"] else 0
            elif (seed,stage)==warm:
                # The silent branch s1 follows s1_start, not the source fork.
                initial=previous[seed,"end"]
            elif stage.endswith("1"):
                initial=previous[seed,"source"]
            else:
                initial=previous[seed,"end"]
            warm=(seed,stage.removesuffix("_start")) if stage.endswith("_start") else None
            previous[seed,"end"]=int(row["alive"])
            updates=int(row["changed"])+int(row["steady"])
            expected=int(row["decisions"])+int(row["alive"])-initial-int(row["births"])
            if updates!=expected:
                raise ValueError(f"{file.name} update mismatch on line {i}")
    return len(previous)//2


def identities(files):
    used=set()
    for name,file in files.items():
        with file.open() as f:
            reader=csv.DictReader(f)
            keys={(int(x["seed"]),int(x.get("host",0))) for x in reader}
        if len(keys)!=96:
            raise ValueError(f"expected 96 origins for {name}")
        flat=[k for pair in keys for k in pair if k]
        if len(set(flat))!=len(flat) or used.intersection(flat):
            raise ValueError(f"repeated key in {name}")
        used.update(flat)
    return len(used)


def execute(script,*args):
    return subprocess.check_output([sys.executable,"-B",HERE/script,*args])


def verify(root):
    root=root.resolve(strict=True)
    m=root/"memory"
    ref=m/"acquire.csv"
    fresh={
        "acquire":ref,
        "edge":m/"edge.csv",
        "unbroken":m/"unbroken.csv",
        "internal":root/"internal/compare.csv",
        "founding":root/"founding/fresh.csv",
        "flexible":m/"flexible.csv",
        "selection":root/"selection/selection.csv",
        "inplace":m/"inplace.csv",
        "independent":root/"independent/fresh.csv",
        "establish":m/"establish.csv",
    }
    sources={**fresh,"duration":m/"duration.csv","anatomy":m/"anatomy.csv",
             "merit":root/"selection/merit.csv","contest":root/"contest/spread.csv"}
    sources["threshold"]=m/"threshold.csv"
    print("Distinct new source and host keys",identities(fresh))
    for name,path in sources.items():
        print(name,"empty intervals verified",check_zero_ticks(path),flush=True)

    for label in ("inplace","unbroken","merit"):
        if check_updates(sources[label])!=96:
            raise ValueError(f"incomplete survivor-update ledger for {label}")

    if __package__:
        from . import demo
    else:
        import demo
    blocks=[]
    for stem,n in [("acquire",31),("duration",49)]:
        rows=(m/(stem+".csv")).read_bytes().splitlines(keepends=True)
        if rows[0].decode("ascii").strip().split(",")!=demo.HEADER or len(rows)!=96*n+1:
            raise ValueError(f"{stem} header or size")
        blocks.append([b"".join(rows[1+i*n:1+i*n+n]) for i in range(96)])
    for i,parts in enumerate(zip(*blocks)):
        demo.record(i,parts)
    print("All 96 individual replay fingerprints agree.")
    with tempfile.TemporaryDirectory() as work:
        viewer=Path(work)/"reader.html"
        execute("independent/viewer.py",fresh["independent"],viewer)
        compare(viewer.read_bytes(),root.parent/"WORLD_READER.html")
        print("Offline reader matches the independent panel.")

    for script,source,effects,args in (
        ("memory/acquire.py","acquire",m/"acquire-effects.csv",[]),
        ("memory/duration.py","duration",m/"duration-effects.csv",["--acquire",ref]),
        ("memory/flexible.py","flexible",m/"flexible-effects.csv",[]),
        ("memory/unbroken.py","unbroken",m/"unbroken-effects.csv",[]),
        ("memory/threshold.py","threshold",m/"threshold-effects.csv",["--independent",fresh["independent"]]),
        ("memory/edge.py","edge",m/"edge-effects.csv",[]),
        ("memory/inplace.py","inplace",m/"inplace-effects.csv",[]),
        ("memory/establish.py","establish",m/"establish-effects.csv",[]),
        ("independent/study.py","independent",root/"independent/effects.csv",[]),
        ("selection/selection.py","selection",root/"selection/selection-effects.csv",[]),
        ("contest/spread.py","contest",root/"contest/spread-effects.csv",["--acquire",ref]),
        ("selection/merit.py","merit",root/"selection/merit-effects.csv",
         ["--independent",fresh["independent"]]),
        ("internal/compare.py","internal",root/"internal/effects.csv",[]),
        ("founding/compare.py","founding",root/"founding/effects.csv",[]),
    ):
        result=execute(script,sources[source],"--score-only",*args)
        compare(result,effects)
        print(source,"matched",len(result.splitlines())-1,"paired effects",flush=True)

    print(execute("selection/replay.py",fresh["selection"],root/"selection/replay.csv",
                  "--score-only").decode().strip())
    compare(execute("contest/tables.py",sources["contest"],"--acquire",ref),
            root/"contest/spread-tables.csv")
    compare(execute("independent/audit.py",fresh["independent"],root/"independent/effects.csv"),
            root/"independent/summary.csv")
    compare(execute("independent/signals.py",fresh["independent"],fresh["unbroken"]),
            root/"independent/signals.csv")
    compare(execute("memory/enumerate_paths.py"),m/"paths.csv")
    print(execute("memory/anatomy.py",m/"anatomy.csv","--flexible",m/"flexible.csv",
                  "--score-only").decode().strip())
    for table,args in (("summary",[]),("examples",["--examples"])):
        compare(execute("memory/interpret.py",m/"anatomy.csv","--flexible",m/"flexible.csv",*args),
                m/f"anatomy-{table}.csv")
    o=root/"origin"
    print(execute("origin/trace.py",ref,o/"ancestry.csv","--score-only").decode().strip())
    print(execute("origin/backward.py",ref,o/"ancestry.csv",o/"backward.csv",
                  "--score-only").decode().strip())
    compare(execute("origin/describe.py",ref,o/"ancestry.csv"),o/"summary.csv")
    compare(execute("origin/describe.py",ref,o/"ancestry.csv","--examples"),o/"examples.csv")

    with tempfile.TemporaryDirectory() as work:
        tmp=Path(work)
        panel=root/"founding"
        execute("founding/audit.py",panel/"fresh.csv",panel/"effects.csv",tmp/"summary.csv")
        compare((tmp/"summary.csv").read_bytes(),panel/"summary.csv")
        compare(execute("internal/tables.py",fresh["internal"]),root/"internal/tables.csv")
        for study in ("erosion","rescue"):
            archived=root/study
            scratch=tmp/study
            shutil.copytree(archived,scratch)
            if study=="erosion":
                execute("erosion/score.py",scratch,"--reference",root/"prior/moderate.csv")
                results="effects trajectories transfers forks windows assays agreement".split()
            else:
                execute("rescue/rescue.py",scratch,"--erosion",tmp/"erosion","--read")
                results="effects panel summary".split()
            for stem in results:
                compare((scratch/(stem+".csv")).read_bytes(),archived/(stem+".csv"))
            print(study,"verified",len(results),"tables",flush=True)
    print("Recorded panels and recomputed results agree.")


def integrity(root):
    root=root.resolve(strict=True)
    hashes=root/"SHA256SUMS"
    seen=set()
    for item in hashes.read_text().splitlines():
        digest,name=item.split("  ",1)
        p=(root/name).resolve(strict=True)
        if not p.is_relative_to(root) or name in seen or name!=p.relative_to(root).as_posix():
            raise ValueError("invalid or duplicate path")
        seen.add(name)
        if hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
            raise ValueError(f"bad digest for {name}")
    if not seen:
        raise ValueError("empty digest list")
    return len(seen)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path,help="extracted root containing SHA256SUMS and data/")
    args=cli.parse_args()
    print("Verified",integrity(args.archive),"file digests")
    verify(args.archive/"data")
