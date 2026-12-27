"""Patch only the serial allocation point in the temporary opening build."""
from pathlib import Path
from examples.research.duet.experience.opening import run

HERE=Path(__file__).resolve().parent


def customize(cu,level,opening,alt):
    s=cu.read_text()
    if not alt:
        s=run.replace(cu,s,"act == 5 && tick < gate::duration",
                      "act == 5 && trial::target.permit(ids[j],tick)")
    else:
        for j in ("slot","static_cast<int>(candidate)"):
            tick="field<std::uint64_t>(row, kHeaderOffset)[kNextAbsoluteTick]"
            action=f"action_get({j})"
            s=run.replace(cu,s,f"!gate::allowed({action}, {tick})",
                          f"({action}!=0 && ({action}!=5 || !trial::target.permit(ids[{j}],{tick})))")
    anchor="        energy[leader] = static_cast<std::int16_t>(energy[leader] - 30);"
    s=run.replace(cu,s,anchor,"""        if (trial::target.intervene(child_id,ids[leader],ids[parent_b],tick,
                                    site,header[kNextAgentId])) continue;
"""+anchor)
    s=run.replace(cu,s,"        header[kNextAgentId] = child_id + 1u;",
                  "        header[kNextAgentId] = child_id + 1u + trial::target.offset(child_id);")
    cu.write_text(s)


def build(root,alt=False):
    return run.build(root,"alt" if alt else "main",HERE/"events.cpp",customize=customize)
