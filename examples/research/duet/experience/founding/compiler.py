"""Compile against a temporary instrumented copy of the paired-reading loop."""
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
FLAGS = ["g++", "-std=c++20", "-O3", "-fno-strict-aliasing"]


def insert(code, anchor, text):
    if code.count(anchor) != 1:
        raise ValueError(f"paired study code changed near {anchor!r}")
    return code.replace(anchor, text+anchor)


def build(tmp, observe=True, source="founding.cpp"):
    args = FLAGS.copy()
    if observe:
        code = (HERE.parent/"sense.hpp").read_text()
        code = insert(code, "struct Rig {",
                      "void first_payment_tick(State&,const std::uint64_t*,const int*,"
                      "const int*,const int*,const int*);\n")
        code = insert(code, "        }\n        assert(long(w.header()[kBirthCount]-births)",
                      "            first_payment_tick(z,uid,old_site,old,actions,intake);\n")
        (tmp/"sense.hpp").write_text(code)
        shutil.copyfile(HERE.parent/"report.hpp", tmp/"report.hpp")
        args += ["-DRECORD_PAYMENTS", "-I", tmp, "-I", HERE.parent]
    exe = tmp/("traced" if observe else "plain")
    subprocess.run(args + [HERE/source, "-o", exe], check=True)
    return exe
