"""Install the reading probes in a private copy of the archived CPU translation unit."""
from hashlib import sha256
import subprocess

from examples.research.duet.experience.duplication.delay.matched import study

native, check = study.native, study.check
SOURCE = native.HERE/"study.cpp"
# Field, flatten timing at scoring, harvest position. The first five slots keep
# the parent driver's ordering for stdout, snapshot names and memory digest.
ORIGINAL = ((0,0,0), (0,0,3), (0,1,0), (1,0,0), (1,1,0))
GRID = tuple((f,t,h) for f in (0,1) for t in (0,1) for h in (0,2,3,4))
BRANCHES = ORIGINAL + tuple(b for b in GRID if b not in ORIGINAL)

# Direct indexing in a two-input chain. Energy takes one tick per row.
# Harvest has two extra ticks only in the first row's sensory transmission.
SYNTHETIC = """
void check_readings() {
    extra::law=3;
    Pair g;
    g.reset(4);
    g.copy[0].bases[input(0)]=1;
    g.copy[0].bases[rank(0)]=1;
    for (int i=1;i<4;++i) g.copy[0].bases[link(i,i-1)]=1;
    Clock clock;
    clock.side[0][rank(0)]=2;
    Circuit net;
    net.express(g,false);
    clock.install(g,net,true);
    assert(net.slots==2);
    Trace h;
    for (int age=1;age<=140;++age) {
        const int x=age%5,y=age%7-3;
        net.advance(x,limit,y);
        h.push(x,0,0,0,y);
        for (int flat:{0,1}) for (int cut:{0,2,3,4}) {
            int v[6];
            replay(net,h,v,cut,flat);
            for (int i=0;i<4;++i) {
                const int k=i+1+(flat ? 0 : 2);
                const int energy=age>i ? (age-i)%5 : 0;
                const int harvest=age<k ? 0 : (k==cut ? y : (age-k+1)%7-3);
                assert(v[i]==energy+harvest);
                if (!flat && !cut) assert(v[i]==net.h[i]);
            }
        }
    }
    std::cout<<"passed crossed harvest checks through wraparound\\n";
}
"""


def transform(text):
    """Reuse the original challenge loop, counters, fees, assertions and snapshots."""
    table = ",".join("{%d,%d,%d}" % b for b in BRANCHES)
    for old, new in (
        ('#include "tests.hpp"', '#include "tests.hpp"\n'+SYNTHETIC),
        ("if (argc==1) return selftest();", "if (argc==1) { check_readings(); return selftest(); }"),
        ("intervention==1 &&", "(intervention&1) &&"),
        ("intervention==2 &&", "(intervention&2) &&"),
        ("intervention==1 ? target : 0,intervention==2", "(intervention&1) ? target : 0,intervention&2"),
        ("Endpoint results[5]{};", """assert(law==3 && period==3 && arm==2 && c.active && ticks==57600);
    struct Probe { int alternate,flat,position; };
    constexpr Probe probes[]={"""+table+"""};
    static_assert(std::size(probes)==16);
    Endpoint results[16]{};"""),
        ("for (int b=0;b<5;++b)", "for (int b=0;b<16;++b)"),
        ("""m->intervention=b==1 ? 1 : (b==2 || b==4 ? 2 : 0);
        const Habitat field(b<3 ? seed : novel,""", """const auto [alternate,flat,position]=probes[b];
        if (position) m->target=position;
        m->intervention=2*flat+(position!=0);
        const Habitat field(alternate ? novel : seed,"""),
        ("supplement(*world,*m,out);", """if (b<5) supplement(*world,*m,out);
        auto* record=std::fopen((path+"."+std::to_string(b)+".memory").c_str(),"wbx");
        assert(record);
        supplement(*world,*m,record);
        if (std::fclose(record)) std::abort();"""),
    ):
        text = native.build.opening.replace(SOURCE, text, old, new)
    return text


def customize(cu, level, directory, alternate):
    native.build.customize(cu, level, directory, alternate)
    path = directory.parent/"duplication/delay/study.cpp"
    path.write_text(transform(path.read_text()))


def sources(mode):
    old = (study.ARCHIVE/(mode+".sources")).read_text()
    original = study.digest(SOURCE)
    patched = sha256(transform(SOURCE.read_text()).encode()).hexdigest()
    check(old.count(original) == 1, "unrecognized parent driver")
    return old.replace(original, patched).encode("ascii")


def build(work, mode):
    exe = native.build.opening.build(work, mode, SOURCE, customize=customize)
    check(native.identity(exe) == sources(mode), "native source mismatch")
    print(mode, subprocess.check_output([exe], cwd=work, text=True).strip(), flush=True)
    return exe
