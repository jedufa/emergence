"""Reproduce the registered signed-versus-silent CPU contrast in two private builds."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[7]))
from examples.research.duet.experience.duplication.delay.matched import audit as previous, study
from examples.research.duet.experience.duplication.delay.matched.readings.run import encoded, table

native, a, check, digest = study.native, study.a, study.check, study.digest
opening = native.build.opening
ARMS = ("intake", "silent")
N = 128
OBSERVE = "extra::observe(site,actions,intake,key);"
SILENT = OBSERVE+"\n        std::fill_n(extra::observed,kCapacity,0);"
FIELD = "779600c00388660177369de2a0eba37022d672f5685fa2a0283cf139b69f6264"
MUTED = "7f23ceb7742a7421d9c72640454e1bc484fc10c099d5701e61a1789cd68fc3d1"


def assignments():
    # Keep law 3, including the silent receptor's rank weights and inherited timing sites.
    for i in range(N):
        yield i, 1707100171+11801*i, 1717100197+11801*i, 3, "intake", "delay"


def sources(arm, mode):
    receipt = (study.ARCHIVE/(mode+".sources")).read_text()
    check(receipt.count(FIELD)==1 and FIELD+"  examples/research/duet/experience/growth/field.hpp" in receipt,
          "unrecognized parent field")
    return (receipt if arm=="intake" else receipt.replace(FIELD, MUTED)).encode("ascii")


def identity():
    plan = study.artifacts(json.loads((HERE/"spec.json").read_bytes()))
    ordered = "seed,arm,field,prefix,ticks\n"+"".join(f"{s},{arm},{f},57600,14400\n"
            for _,s,f,*_ in assignments() for arm in ARMS)
    check(plan["assignments.csv"] == ordered.encode(), "assignment order")
    frozen = dict(protocol=digest(HERE/"PROTOCOL.md"), plan=sha256(plan["manifest.json"]).hexdigest(),
                  assignments=sha256(plan["assignments.csv"]).hexdigest(),
                  gpu_exclusions="1aa399d7f6fa4c2ab67a8e4d2108615ec63000a4a8aa134d39da03a445e50ce1",
                  matched=digest(previous.DATA/"main.csv"))
    check(frozen["protocol"]=="221932650df6c7721250a3d4f81a56f9958c139e16e49d81e0a86bd462762507" and
          frozen["plan"]=="8df2f8aafd5fe4ec79dd38777015ad0c3365b7b2049ab07227d8bc33e0a9e893" and
          frozen["assignments"]=="5fb218a259f02005b2be86093a39ecbf8352b1c6c705176979a3a23639fbe85e" and
          frozen["matched"]=="2f9d8c3cff700ed856fb8eaac32ec1531a9934170c2d28798fd27c26560e42f0",
          "registration or archive drift")
    return dict(**frozen, registration="7296d19e32235f14b528a4edb5d14ff4ac21644a",
                runner=digest(HERE/"run.py"), parent=study.identity(),
                sources={f"{arm}-{mode}":sha256(sources(arm, mode)).hexdigest()
                         for mode in study.MODES for arm in ARMS})


def controls():
    previous.verify()
    rows = study.checked_table(previous.DATA/"main.csv", study.assignments())
    witness = next(r for r in rows if r["sensor"]=="intake" and r["arm"]=="delay"
                   and r["normal_active"] and r["timing"])
    check(witness["seed"]==1687111920, "positive control drift")
    old = study.checked_table(study.ARCHIVE/"controls-main.csv", native.CONTROLS)
    return {"intake":[*old,witness], "silent":old[:1]}


def customize(cu, level, directory, alternate):
    native.build.customize(cu, level, directory, alternate)
    field = directory.parent/"growth/field.hpp"
    check(digest(field)==FIELD, "intake field drift")
    field.write_text(opening.replace(field, field.read_text(), OBSERVE, SILENT))
    check(digest(field)==MUTED, "silent field drift")


def synthetic(exe):
    """Compile the exact hook against the transformed translation unit, without playing a world."""
    root = exe.parent/(exe.name+"-source")
    source = (native.HERE.parent/"feedback/experiment.cpp").relative_to(study.ROOT)
    hook = (root/opening.HERE.parent.relative_to(study.ROOT)/"growth/field.hpp").read_text()
    check(hook.count(SILENT)==1, "missing silent hook")
    probe = '''#include "''' + str(source) + '''"
int main() {
    int site[kCapacity]{}, actions[kCapacity]{}, intake[kCapacity]{};
    uint2 key{91,17};
    extra::law=3;
    actions[0]=actions[1]=5;
    intake[0]=6;
    intake[1]=-5;
    site[2]=-1;
    extra::observed[2]=3;
    ''' + OBSERVE + '''
    assert(extra::observed[0]==6 && extra::observed[1]==-5 && extra::observed[2]==3);
    ''' + SILENT + '''
    for (int x:extra::observed) assert(x==0);
    assert(intake[0]==6 && intake[1]==-5 && extra::law==3);
}
'''
    binary = exe.with_suffix(".probe")
    subprocess.run(["g++","-std=c++20","-DDUET_UNITS=2","-x","c++","-","-o",binary],
                   input=probe, text=True, cwd=root, check=True)
    subprocess.run([binary], cwd=root, check=True)


def build(root, arm, mode):
    root.mkdir(exist_ok=True)
    exe = opening.build(root, mode, native.HERE/"study.cpp",
                        customize=customize if arm=="silent" else native.build.customize)
    check(native.identity(exe)==sources(arm,mode), "transformed source drift")
    print(arm, mode, subprocess.check_output([exe], cwd=root, text=True).strip(), flush=True)
    if arm=="silent":
        synthetic(exe)
    return exe


def silent_check(row):
    check(not any(row[k] for k in ("changed","both","late_changed","cut_altered")),
          f"silent harvest response at {row['seed']}")
    check(all(row["normal_"+k]==row["cut_"+k] for k in (*a.MEASURES,"sha256")),
          f"silent substitution changed branch at {row['seed']}")


def bind(out, frozen):
    """Never adopt an unbound cache, including on an interrupted first run."""
    manifest = out/"identity.json"
    check(not any(p.is_symlink() for p in out.rglob("*")), "unexpected link in output")
    entries = {p.name for p in out.iterdir()} - {".lock"}
    check(not entries or manifest.is_file(), "unbound output directory")
    allowed = {"identity.json","summary.json","pairs.csv"}
    for label, expected in frozen["sources"].items():
        folder = out/("work-"+label)
        allowed.update((folder.name, label+".csv", "controls-"+label+".csv"))
        if folder.exists():
            path = folder/"source.sha256"
            check(path.is_file() and path.read_bytes()==(expected+"\n").encode(), "unbound build "+label)
    check(entries <= allowed, "unknown output artifacts")
    native.save(manifest, encoded(frozen))


def run(out, jobs):
    out = out.resolve()
    check(not out.is_relative_to(study.ROOT) and 1<=jobs<=4, "choose private storage and one to four workers")
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    check(not (out/".lock").is_symlink(), "unexpected writer lock link")
    with (out/".lock").open("ab") as lock, tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(jobs) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = identity()
        bind(out, frozen)
        archived = controls()
        builds = {}
        for mode in study.MODES:
            for arm in ARMS:
                exe = build(Path(work)/arm, arm, mode)
                name = f"{arm}-{mode}"
                folder = out/("work-"+name)
                folder.mkdir(exist_ok=True)
                native.save(folder/"source.sha256", (frozen["sources"][name]+"\n").encode())
                actual = list(pool.map(lambda r:study.case(exe, folder, study.key(r)), archived[arm]))
                check(actual==archived[arm], "archived control disagreement "+name)
                native.table(out/("controls-"+name+".csv"), actual)
                builds[arm,mode] = exe, folder
                print(name, "controls exact", flush=True)
        check(identity()==frozen, "input changed during controls")
        pending = {pool.submit(study.case, *builds[arm,mode], k):(arm,mode,k)
                   for k in assignments() for mode in study.MODES for arm in ARMS}
        results = {}
        try:
            for future in as_completed(pending):
                arm, mode, key = pending[future]
                row = future.result()
                if arm=="silent":
                    silent_check(row)
                other = "alt" if mode=="main" else "main"
                check(results.get((arm,other,key),row)==row, f"alternate disagreement {arm} {key}")
                results[arm,mode,key] = row
                if len(results)%32==0:
                    print(len(results), "/", len(pending), "rows checked", flush=True)
        except BaseException:
            for job in pending:
                job.cancel()
            raise
        check(identity()==frozen, "input changed during replay")
        for arm,mode in builds:
            native.table(out/f"{arm}-{mode}.csv", [results[arm,mode,k] for k in assignments()])


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--jobs", type=int, choices=range(1,5), default=4)
    args = cli.parse_args()
    run(args.out, args.jobs)
