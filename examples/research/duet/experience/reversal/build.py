"""Compile a local adapter for the established single-input W32 study."""
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
MEMORY=HERE.parent/"memory"


def build(tmp,source="pilot.cpp"):
    # Require each anchor once so a changed observation loop cannot pass silently.
    text=(MEMORY/"cell.hpp").read_text()
    for old,new in (("const WorldRisk& env","const auto& env"),
                    ("(!mutation && (op==normal || op==disconnect))","(op==normal || op==disconnect)")):
        if text.count(old)!=1:
            raise ValueError(f"unrecognized transition loop for {old}")
        text=text.replace(old,new)
    (tmp/"cell.hpp").write_text(text)
    exe=tmp/"experiment"
    subprocess.run(["g++","-std=c++20","-O3","-fno-strict-aliasing","-DDUET_UNITS=2",
                    "-I",tmp,"-I",MEMORY,HERE/source,"-o",exe],check=True)
    return exe
