"""Apply limited edits to a disposable W32 serial kernel, never the default engine."""
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
NATIVE = Path("engine/perf/cuda_full_evolution_v2/native")
EXAMPLES = Path("examples/research")


def edit(text,old,new):
    if text.count(old)!=1:
        raise ValueError(f"anchor drift in the serial kernel, expected once: {old[:64]}")
    return text.replace(old,new)


def patch(text):
    pre, sep, body = text.partition("template <typename ActionGetter>\n__device__ std::uint16_t choose_min_uid_mate(")
    if not sep:
        raise ValueError("missing serial mating function")
    pre = edit(pre, "            ++header[kDeathCount];", """            ++header[kDeathCount];
            opportunity::current.ledger->death(ids[slot],age[slot],next_energy,lifespan);""")
    choose,sep2,tail = body.partition("__device__ std::uint16_t minimum_empty_birth_site(")
    choose = edit(choose, "    if (!is_alive(alive, slot)", """    auto& gate=opportunity::current;
    if (is_alive(alive,slot) && action_get(slot)==0) ++gate.rests;
    if (!is_alive(alive, slot)""")
    choose = edit(choose, "    const bool sex =", "    ++gate.eligible;\n    const bool sex =")
    choose = edit(choose,"direction <= 4","direction <= gate.neighbors")
    choose = edit(choose,"movement_target(position[slot], direction)","partner_site(position[slot], direction)")
    choose = edit(choose,"        if (ids[candidate] < selected_uid) {","""        gate.edges+=slot<candidate;
        if (ids[candidate] < selected_uid) {""")
    choose = edit(choose,"    return selected;", "    gate.directed+=selected!=kEmpty;\n    return selected;")
    left,sep3,tail = tail.partition("__device__ void commit_births_reference(")
    commit,sep4,right = tail.partition("__device__ void commit_child_warp(")
    if not sep2 or not sep3 or not sep4:
        raise ValueError("missing serial boundary")
    commit = edit(commit, "    auto* header =", """    auto& gate=opportunity::current;
    gate_start(row,action_get,minimum_energy,tick);
    auto* header =""")
    commit = edit(commit, "        const std::uint16_t site = minimum_empty_birth_site", """        ++gate.mutual;
        const std::uint16_t site = minimum_empty_birth_site""")
    commit = edit(commit, "        if (site != kEmpty) {", "        if (site != kEmpty) {\n            ++gate.sites;")
    commit = edit(commit, "        const int incumbent = site_winner_slots[site];",
                  "        const int incumbent = site_winner_slots[site];\n        gate.winners+=incumbent<0;")
    commit = edit(commit, "    while (true) {", "    while (gate.left > 0) {")
    commit = edit(commit, "        energy[leader] = static_cast", """        gate.accepted(leader,parent_b,site);
        gate.ledger->child(child_id,ids[leader],ids[parent_b],energy[leader],energy[parent_b],minimum_energy);
        gate.ledger->expected[leader]=energy[leader]-15;
        gate.ledger->expected[parent_b]=energy[parent_b]-15;
        energy[leader] = static_cast""")
    commit = edit(commit, "        ++header[kBirthCount];\n    }", """        ++header[kBirthCount];
    }
    gate_end();""")
    return (pre+(HERE/"shadow.hpp").read_text()+"\n"+sep+choose+sep2+left+sep3+commit+sep4+right)


def prepare(work):
    for sub in (EXAMPLES,NATIVE):
        shutil.copytree(REPO/sub,work/sub,ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    cu = work/NATIVE/"full_evolution_v2.cu"
    cu.write_text(patch(cu.read_text()))
    return work/HERE.relative_to(REPO)/"world.cpp"


def build(work, *, original=False, source=None):
    if source is None:
        source=HERE/"world.cpp" if original else prepare(work)
    exe=work/"world"
    cmd=["g++","-std=c++20","-DDUET_UNITS=2","-fno-strict-aliasing"]
    cmd+=["-O2","-DORIGINAL","-ftrivial-auto-var-init=pattern"] if original else ["-O3"]
    subprocess.run([*cmd,source,"-o",exe],check=True)
    return exe
