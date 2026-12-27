"""Run the prospectively fixed gradual-closure comparison in a disposable host build."""
import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[6]))
from examples.research.duet.experience.opening import follow, local, run
from examples.research.duet.experience.upkeep.run import require

SEEDS = tuple(4271000011 + 13007*i for i in range(24))
REPEAT = tuple(4271000011 + 13007*i for i in range(24,72))
RULES = {"R": 0, "L": 2, "A": 4, "T": 5}
ARMS = tuple(cost + code for cost in "PS" for code in RULES)
# K holds a *rule identifier*, never the instantaneous degree bound.
STAGES = [f"gather_parents_{i}" for i in range(1, 6)]
HEADER = [*local.HEADER[:local.HEADER.index("height")], *STAGES,
          *local.HEADER[local.HEADER.index("height"):]]


def config(name):
    require(name in ARMS, "unknown rule")
    return ("own128" if name[0] == "P" else "pool128", RULES[name[1]])


def customize(cu, level, opening, alternate):
    local.customize(cu, level, opening, alternate)
    degree = opening/"degree.hpp"
    # Same input, two evaluations of the phases. Stages are observed for
    # every rule, even when the law itself has no clock.
    stage = "step<=600 ? 0 : step<=1200 ? 1 : step<=1800 ? 2 : step<=2400 ? 3 : 4" \
        if alternate else "tick>=2400 ? 4 : unsigned(tick/600)"
    clock = """
unsigned rule, stage;
inline void advance(std::uint64_t tick) {
    const auto step=tick+1;
    stage=STAGE_EXPR;
    ceiling=rule==5 ? 4-stage : rule==4 && stage==4 ? 0 : rule;
    // Independently check the limit before each mate choice.
    const unsigned check=rule==5 ?
        unsigned(step<=600) + unsigned(step<=1200) + unsigned(step<=1800) + unsigned(step<=2400)
        : rule==4 ? 4u*unsigned(step<=2400) : rule;
    assert(ceiling==check && ceiling<=4);
}
""".replace("STAGE_EXPR", stage)
    body = run.replace(degree, degree.read_text(), "long first_allowed{};", "long first_allowed{};\n"+clock)
    body = run.replace(degree, body, "struct Proximity {", "struct Proximity {\n    long stages[5]{};")
    degree.write_text(body)
    place = "    gate::prepare(row, action_get, minimum_energy);"
    cu.write_text(run.replace(cu, cu.read_text(), place, "    gate::advance(tick);\n"+place))
    world = opening/"world.cpp"
    place = "++gate::proximity.paid[gate::degree[p]];"
    world.write_text(run.replace(world, world.read_text(), place, place+"""
                assert(gate::stage==(step>2400 ? 4 : (step-1)/600));
                ++gate::proximity.stages[gate::stage];"""))
    src = opening/"long.cpp"
    body = src.read_text().replace("gate::ceiling", "gate::rule")
    body = run.replace(src, body, "(gate::rule>4 || gate::rule==3)",
                        "(gate::rule>5 || gate::rule==3 || gate::rule==1)")
    body = run.replace(src, body, "    gate::proximity.emit();", """    gate::proximity.emit();
    for (auto v:gate::proximity.stages) std::cout<<v<<',';""")
    src.write_text(body)


def build(tmp, alternate=False):
    mode = "alt" if alternate else "main"
    return run.build(tmp, mode, run.HERE/"long.cpp", customize=customize)


def simulate(exe, key, work):
    return follow.one(exe, key, work, level=config, header=HEADER)


def generate(out, jobs, controls, seeds):
    if controls:
        keys = [(seeds[0], arm) for arm in ARMS]
        follow.run(out/"alt.csv", keys, jobs, compile_study=lambda tmp: build(tmp, True),
                   simulate=simulate, header=HEADER)
        old_keys = [(seed, arm[0]+("0" if arm[1]=="R" else "2400"))
                    for seed, arm in keys if arm[1] in "RA"]
        follow.run(out/"clock.csv", old_keys, jobs)
    else:
        keys = [(seed, arm) for seed in seeds for arm in ARMS]
        follow.run(out/"panel.csv", keys, jobs, compile_study=build, simulate=simulate, header=HEADER)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--jobs", type=int, default=2, choices=(1, 2))
    cli.add_argument("--controls", action="store_true")
    cli.add_argument("--repeat", action="store_true", help="use the independent 48-origin repeat")
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    generate(args.out, args.jobs, args.controls, REPEAT if args.repeat else SEEDS)
