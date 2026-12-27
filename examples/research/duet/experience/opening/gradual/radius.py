"""Stationary 5x5 crowding experiment with a nonintervening four-neighbor check."""
import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[6]))
from examples.research.duet.experience.opening import follow, local, run
from examples.research.duet.experience.opening.gradual import panel
from examples.research.duet.experience.upkeep.run import require

ARMS = ("PW", "SW")
SEEDS = panel.REPEAT
FIELDS = ["both", "w_only", "l_only", "neither", "max_parent_density"]
HEADER = [*local.HEADER[:local.HEADER.index("height")], *FIELDS,
          *local.HEADER[local.HEADER.index("height"):]]


def config(name):
    require(name in ARMS, "unknown wide rule")
    return ("own128" if name[0]=="P" else "pool128", 8)


# Primary count visits all occupied cells other than the center.
# Alternative counts empty sites, including the (occupied) center.
COUNTS = """
namespace gate {
unsigned wide(const std::uint16_t* at, int site) {
    unsigned count=0;
    for (int dy=-2; dy<=2; ++dy)
        for (int dx=-2; dx<=2; ++dx)
            if (dx || dy) {
                const int y=(site/32+dy+32)%32, x=(site%32+dx+32)%32;
                count+=at[32*y+x]!=kEmpty;
            }
    return count;
}

unsigned from_free(const std::uint16_t* at, int site) {
    assert(at[site]!=kEmpty);
    unsigned free=0;
    for (int i=0; i<25; ++i) {
        const int base=(site-(site&31)+(i/5-2)*32+1024)&1023;
        const int column=(site+(i%5)-2+32)&31;
        free+=at[base+column]==kEmpty;
    }
    return 24-free;
}
}
"""


def customize(cu, level, opening, alternate):
    local.customize(cu, level, opening, alternate)
    degree = opening/"degree.hpp"
    body = run.replace(degree, degree.read_text(), "long first_allowed{};", """long first_allowed{};
unsigned density[512]{};
bool narrow[512]{};""")
    body = run.replace(degree, body, "struct Proximity {", """struct Proximity {
    long eligibility[4]{};
    unsigned max_parent_density{};""")
    degree.write_text(run.replace(degree, body, "degree[j]<=ceiling", "density[j]<=ceiling"))
    geo = opening/"geometry.hpp"
    body = run.replace(geo, geo.read_text(), "        degree[j]=n;", """        degree[j]=n;
        narrow[j]=n<=2;
        density[j]=wide(occupied,pos[j]);
        if (energy[j]>=minimum) assert(density[j]==from_free(occupied,pos[j]));""")
    body = run.replace(geo, body, "    return free+ceiling>=4;", """    assert(narrow[j]==(free>=2));
    return from_free(at,site)<=ceiling;""")
    body = run.replace(geo, body, "                proximity.admitted+=pass;", """                proximity.admitted+=pass;
                const bool small=(a==0 || narrow[j]) && (b==0 || narrow[k]);
                ++proximity.eligibility[(!pass)*2+(!small)];""")
    geo.write_text(COUNTS+body)
    world = opening/"world.cpp"
    place = "++gate::proximity.paid[gate::degree[p]];"
    world.write_text(run.replace(world, world.read_text(), place, place+"""
                assert(gate::density[p]>=gate::degree[p] && gate::density[p]<=8);
                auto& high=gate::proximity.max_parent_density;
                high=std::max(high,gate::density[p]);"""))
    src = opening/"long.cpp"
    body = run.replace(src, src.read_text(), "(gate::ceiling>4 || gate::ceiling==3)", "gate::ceiling!=8")
    src.write_text(run.replace(src, body, "    gate::proximity.emit();", """    gate::proximity.emit();
    for (auto v:gate::proximity.eligibility) std::cout<<v<<',';
    std::cout<<gate::proximity.max_parent_density<<',';"""))


def build(tmp, alternate=False):
    mode = "alt" if alternate else "main"
    return run.build(tmp, mode, run.HERE/"long.cpp", customize=customize)


def simulate(exe, key, work):
    return follow.one(exe, key, work, level=config, header=HEADER)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--jobs", type=int, default=2, choices=(1, 2))
    cli.add_argument("--controls", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    seeds = SEEDS[:1] if args.controls else SEEDS
    filename = "alt.csv" if args.controls else "panel.csv"
    follow.run(args.out/filename, [(s, a) for s in seeds for a in ARMS], args.jobs,
               compile_study=lambda tmp: build(tmp, args.controls), simulate=simulate, header=HEADER)
