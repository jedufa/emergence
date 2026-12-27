"""Temporary observation hook for memory/cell.hpp. No source tree edits."""
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
MEMORY=HERE.parent/"memory"
FLAGS=["g++","-std=c++20","-O3","-fno-strict-aliasing","-DDUET_UNITS=2"]


def build(tmp, pilot=False, observe=True, source="independent.cpp"):
    args=FLAGS.copy()
    if pilot:
        args.append("-DPILOT")
    if observe:
        code=(MEMORY/"cell.hpp").read_text()
        anchor="        }\n        assert(q.first==z.m.breeders"
        if code.count(anchor)!=1:
            raise ValueError("payment hook not located")
        # Header gives access to the same independent first-payment observer
        # as in the founding study without changing either simulator.
        code='#include "payments.hpp"\n'+code.replace(
            anchor, "            payments.observe(z,id,site,old,actions,intake);\n"+anchor)
        (tmp/"cell.hpp").write_text(code)
        args+=["-DRECORD_BALANCES","-I",tmp,"-I",HERE.parent/"founding","-I",HERE.parent]
    exe=tmp/("instrumented" if observe else "plain")
    subprocess.run(args+["-I",MEMORY,HERE/source,"-o",exe],check=True)
    return exe
