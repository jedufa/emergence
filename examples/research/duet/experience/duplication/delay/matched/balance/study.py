"""Reproduce the two changes at the challenge separately in three selected histories."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[7]))
from examples.research.duet.experience.duplication.delay import energy
from examples.research.duet.experience.duplication.delay.matched import study as base
from examples.research.duet.experience.duplication.delay.matched.readings.run import encoded, table

a, check, native = base.a, base.check, base.native
PILOT = base.ARCHIVE
PANEL = PILOT.parent/"energy"
CASES = ((1667406903, "delay"), (1647111814, "delay"), (1668221172, "sham"))
SCORES = ("intact", "fourth", "flat")
# Keep the original five branch positions so the combined historical memory digest
# includes the same live records in exactly the same order.
ORIGINAL = ((0,384,0,0), (0,384,0,1), (0,384,0,2), (1,384,0,0), (1,384,0,2))
GRID = tuple((f,r,p,s) for r in (384,144) for p in (0,1) for f in (0,1) for s in range(3))
BRANCHES = ORIGINAL + tuple(b for b in GRID if b not in ORIGINAL)
HEADER = ("seed","field","risk","pooled","score",*a.MEASURES,"state_sha256","memory_sha256")
DRIVER = PILOT.parent/"study.cpp"


def transform():
    probes = ",".join("{%d,%d,%d,%d}" % b for b in BRANCHES)
    text = DRIVER.read_text()
    for before, after in (
        ("Endpoint results[5]{};", """assert(law==0 && period==3 && (arm==1 || arm==2) && c.active && ticks==57600);
    struct Probe { int alternate,risk,pooled,score; };
    constexpr Probe probes[]={"""+probes+"""};
    static_assert(std::size(probes)==24);
    Endpoint results[24]{};"""),
        ("b<5;++b) {", "b<24;++b) {\n        const auto [alternate,risk,pooled,score]=probes[b];"),
        ("m->pool=false;", "m->pool=pooled;"),
        ("m->intervention=b==1 ? 1 : (b==2 || b==4 ? 2 : 0);", "m->intervention=score;"),
        ("field(b<3 ? seed : novel,", "field(alternate ? novel : seed,"),
        ("field,14400,384,false,", "field,14400,risk,false,"),
        ("supplement(*world,*m,out);", """if (b<5) supplement(*world,*m,out);
        auto* record=std::fopen((path+"."+std::to_string(b)+".memory").c_str(),"wbx");
        assert(record);
        supplement(*world,*m,record);
        if (std::fclose(record)) std::abort();"""),
    ):
        text = native.build.opening.replace(DRIVER, text, before, after)
    return text


def customize(cu, level, directory, alternate):
    native.build.customize(cu, level, directory, alternate)
    source = directory.parent/"duplication/delay/study.cpp"
    check(source.read_bytes()==DRIVER.read_bytes(), "unexpected driver transformation")
    source.write_text(transform())


def sources(mode):
    old = (PILOT/(mode+".sources")).read_text()
    original = base.digest(DRIVER)
    check(old.count(original)==1, "parent driver drift")
    return old.replace(original, sha256(transform().encode()).hexdigest()).encode("ascii")


def identity():
    files = {"protocol":(HERE/"PROTOCOL.md","5bd2a6d8f3b852b6a4a797dbe7829338ff4e38f640d333340c0f8d3c2ff42614"),
             "panel":(PANEL/"main.csv","cda33782f980d979b8d2a8163c93dfc4deb7351f4188ec844d56655428ccdaa8"),
             "pilot":(PILOT/"main.csv","9cadf0cc6b72c65e5e24f8fa7069d10078b4f7b66f9fb13e7e0d4b216f3c450e")}
    for label, (path, expected) in files.items():
        check(base.digest(path)==expected, f"{label} drift")
    return dict(registration="b2fb047284816d4468d01299fdace090ac00ecae",
                inputs={k:v[1] for k,v in files.items()}, runner=base.digest(Path(__file__)),
                native_sources={mode:sha256(sources(mode)).hexdigest() for mode in base.MODES})


def parents():
    panel = energy.validate_main(PANEL, PILOT)
    pilot = a.validate(PILOT)
    rows = []
    for seed, arm in CASES:
        cohort = pilot if seed==1647111814 else panel
        r, = [r for r in cohort if r["seed"]==seed and r["sensor"]=="energy"
              and r["period"]==3 and r["arm"]==arm and r["active"]]
        rows.append(r)
    return rows


def key(parent, probe):
    alternate, risk, pooled, score = probe
    return parent["seed"], parent["field" if alternate else "seed"], risk, pooled, SCORES[score]


def execute(exe, out, parent):
    seed = parent["seed"]
    path = out/str(seed)
    path.mkdir()
    line = f"{seed} {parent['field']} 3 0 {a.ARMS.index(parent['arm'])}\n"
    with (path/"out").open("x") as stdout, (path/"err").open("x") as stderr:
        subprocess.run([exe, "frame"], cwd=path, input=line, text=True, stdout=stdout, stderr=stderr, check=True)
    values = list(map(int,(path/"out").read_text().strip().split(",")))
    check(values[0]==seed,"wrong native seed")
    width = len(a.MEASURES)
    start = len(values)-len(BRANCHES)*width
    files = [path/("frame"+s) for s in ("", ".entry", ".0", ".1", ".2", ".3", ".4", ".memory")]
    old = [*base.key(parent), *values[1:start+5*width], *map(base.digest,files)]
    check(dict(zip(a.HEADER,old,strict=True))==parent,f"source replay mismatch {seed}")
    rows = {}
    for i, probe in enumerate(BRANCHES):
        j = start+i*width
        state = path/f"frame.{i}"
        check(state.stat().st_size>=265472,"short endpoint")
        data = (*key(parent,probe), *values[j:j+width], base.digest(state), base.digest(path/f"frame.{i}.memory"))
        rows[probe] = dict(zip(HEADER,data,strict=True))
    ordered = [rows[p] for p in GRID]
    native.save(path/"branches.csv", table(ordered, HEADER))
    return ordered


def build(work, mode):
    exe = native.build.opening.build(work, mode, DRIVER, customize=customize)
    check(native.identity(exe)==sources(mode), "native source mismatch")
    print(mode,subprocess.check_output([exe], cwd=work, text=True).strip(),flush=True)
    return exe


def replay(out):
    frozen = identity()
    data = parents()
    native.save(out/"identity.json", encoded(frozen))
    builds = {mode:build(out, mode) for mode in base.MODES}
    reference = {}
    for mode, exe in builds.items():
        folder = out/("work-"+mode)
        folder.mkdir()
        completed = {}
        with ThreadPoolExecutor(len(CASES)) as pool:
            jobs = {pool.submit(execute,exe,folder,p):p["seed"] for p in data}
            for job in as_completed(jobs):
                seed = jobs[job]
                completed[seed] = job.result()
                check(not reference or completed[seed]==reference[seed], "alternate disagreement")
                print(mode, len(completed), "/", len(data), flush=True)
        check(identity()==frozen, "input changed during replay")
        reference = completed
        ordered = [r for seed,_ in CASES for r in completed[seed]]
        native.save(out/(mode+".csv"), table(ordered,HEADER))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    output = args.out.resolve()
    check(not output.is_relative_to(base.ROOT),"use a private directory")
    output.mkdir(mode=0o700,parents=True,exist_ok=False)
    with (output/".lock").open("xb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        replay(output)
