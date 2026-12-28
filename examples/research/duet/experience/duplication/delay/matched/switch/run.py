"""Replay selected signed/silent parents and switch only future challenge observations."""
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
from examples.research.duet.experience.duplication.delay.matched.signal import audit as previous, run as base

a, check, native, digest = base.a, base.check, base.native, base.digest
encoded, table = base.encoded, base.table
DRIVER = native.HERE/"study.cpp"
BRANCHES = (*a.BRANCHES, "switch", "novelswitch")
HEADER = ("idx","seed","field","development","challenge","branch",*a.MEASURES,"state_sha256","memory_sha256")
FIELD = "3bdafa6488279eb521a6ce9a1134e7404df2d50cd8ad24885be27e881e5cd174"
SELECTED = (8,20,52,57,89,104,114,120)


def parents():
    previous.verify()
    left,right = [base.study.checked_table(previous.DATA/f"{arm}-main.csv",base.assignments()) for arm in base.ARMS]
    ranked = [(x,y) for x,y in zip(left,right,strict=True) if x["active"] and y["active"]
              and x["normal_active"] and not y["normal_active"]]
    check(len(ranked)==18, "eligible population drift")
    selected = [ranked[(2*i+1)*18//16] for i in range(8)]
    check(tuple(x["idx"] for x,_ in selected)==SELECTED, "selection drift")
    return [(arm,r) for pair in selected for arm,r in zip(base.ARMS,pair,strict=True)]


def transform():
    text = DRIVER.read_text()
    for before, after in (
        ("int arm{},target{},intervention{};", "bool silent{};\n    int arm{},target{},intervention{};"),
        ("int period,law,arm;", "int period,law,arm,mute;"),
        ("period>>law>>arm) ||", "period>>law>>arm>>mute) || (mute!=0 && mute!=1) ||"),
        ("w.arm=arm;", "w.arm=arm;\n    w.silent=mute;"),
        ("Endpoint results[5]{};", """assert(law==3 && period==3 && arm==2 && c.active && ticks==57600);
    Endpoint results[7]{};"""),
        ("b<5;++b) {", "b<7;++b) {"),
        ("m->pool=false;", """assert(m->silent==w.silent);
        if (b>=5) m->silent=!w.silent;
        m->pool=false;"""),
        ("field(b<3 ? seed : novel,", "field((b<3 || b==5) ? seed : novel,"),
        ("supplement(*world,*m,out);", """if (b<5) supplement(*world,*m,out);
        auto* record=std::fopen((path+"."+std::to_string(b)+".memory").c_str(),"wbx");
        assert(record);
        supplement(*world,*m,record);
        if (std::fclose(record)) std::abort();"""),
    ):
        text = base.opening.replace(DRIVER,text,before,after)
    return text


def customize(cu, level, directory, alternate):
    native.build.customize(cu,level,directory,alternate)
    source = directory.parent/"duplication/delay/study.cpp"
    field = directory.parent/"growth/field.hpp"
    check(source.read_bytes()==DRIVER.read_bytes() and digest(field)==base.FIELD, "parent transformation drift")
    source.write_text(transform())
    observer = base.OBSERVE+"""
        if constexpr (requires { observer.silent; })
            if (observer.silent) std::fill_n(extra::observed,kCapacity,0);"""
    field.write_text(base.opening.replace(field,field.read_text(),base.OBSERVE,observer))
    check(digest(field)==FIELD, "observation hook drift")


def sources(mode):
    old = base.sources("intake",mode).decode("ascii")
    check(old.count(digest(DRIVER))==1, "parent source drift")
    driver = sha256(transform().encode()).hexdigest()
    return old.replace(digest(DRIVER),driver).replace(base.FIELD,FIELD).encode("ascii")


def build(root, mode):
    exe = base.opening.build(root,mode,DRIVER,customize=customize)
    check(native.identity(exe)==sources(mode), "native source mismatch")
    print(mode,subprocess.check_output([exe],cwd=root,text=True).strip(),flush=True)
    return exe


def identity():
    protocol = digest(HERE/"PROTOCOL.md")
    check(protocol=="503aa480b350e7d6a29ee5e286c5da4bfe73bdc0ec37ae46107372c6a78e62e3","registration drift")
    parents = {arm:digest(previous.DATA/f"{arm}-main.csv") for arm in base.ARMS}
    check(parents==dict(intake="0163bf67715e8dd8bac29ff54c936fbe1483a400e9034b3f65d38ac9eeb33092",
                        silent="d169b21dbfb725a528fa78f98a73e0cda54bb1b3e98e8d672fd298760ce358e6"),
          "registered parent drift")
    return dict(registration="2b9163790ee0b783c5f18860834d6e84d17de203", protocol=protocol, runner=digest(HERE/"run.py"),
                inputs=parents, parent=digest(previous.DATA/"summary.json"),
                native_sources={mode:sha256(sources(mode)).hexdigest() for mode in base.study.MODES})


def key(parent, arm, b):
    alternate = b in (3,4,6)
    treatment = arm if b<5 else base.ARMS[1-base.ARMS.index(arm)]
    return parent["idx"], parent["seed"], parent["field" if alternate else "seed"], arm, treatment, BRANCHES[b]


def path_for(root, arm, parent):
    return root/f"{parent['seed']}-{arm}"


def execute(exe, out, arm, parent):
    path = path_for(out,arm,parent)
    path.mkdir()
    line = f"{parent['seed']} {parent['field']} 3 3 2 {base.ARMS.index(arm)}\n"
    with (path/"out").open("x") as stdout, (path/"err").open("x") as stderr:
        subprocess.run([exe,"frame"],cwd=path,input=line,text=True,stdout=stdout,stderr=stderr,check=True)
    values = list(map(int,(path/"out").read_text().strip().split(",")))
    check(values[0]==parent["seed"],"incorrect native seed")
    width = len(a.MEASURES)
    start = len(values)-len(BRANCHES)*width
    files = [path/("frame"+s) for s in ("",".entry",".0",".1",".2",".3",".4",".memory")]
    old = [*base.study.key(parent),*values[1:start+5*width],*map(digest,files)]
    check(dict(zip(a.HEADER,old,strict=True))==parent, f"source replay mismatch {path.name}")
    rows = []
    for b in range(len(BRANCHES)):
        state = path/f"frame.{b}"
        check(state.stat().st_size>=265472,"short endpoint")
        counters = values[start+b*width:start+(b+1)*width]
        data = (*key(parent,arm,b),*counters,digest(state),digest(path/f"frame.{b}.memory"))
        rows.append(dict(zip(HEADER,data,strict=True)))
    native.save(path/"branches.csv",table(rows,HEADER))
    return rows


def replay(out):
    frozen = identity()
    data = parents()
    native.save(out/"identity.json",encoded(frozen))
    builds = {mode:build(out,mode) for mode in base.study.MODES}
    reference = {}
    for mode,exe in builds.items():
        folder = out/("work-"+mode)
        folder.mkdir()
        completed = {}
        with ThreadPoolExecutor(4) as pool:
            jobs = {pool.submit(execute,exe,folder,arm,r):i for i,(arm,r) in enumerate(data)}
            try:
                for job in as_completed(jobs):
                    i = jobs[job]
                    completed[i] = job.result()
                    check(not reference or completed[i]==reference[i],"alternate disagreement")
                    print(mode,len(completed),"/",len(data),flush=True)
            except BaseException:
                for job in jobs:
                    job.cancel()
                raise
        check(identity()==frozen, "input changed during replay")
        reference = completed
        ordered = [r for i in range(len(data)) for r in completed[i]]
        native.save(out/(mode+".csv"),table(ordered,HEADER))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    output = cli.parse_args().out.resolve()
    check(not output.is_relative_to(base.study.ROOT),"use a private directory")
    output.mkdir(mode=0o700,parents=True,exist_ok=False)
    with (output/".lock").open("xb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        replay(output)
