"""Cross-check both wide density functions at every torus center and single-cell offset."""
from pathlib import Path
import subprocess
import sys
import tempfile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[6]))
from examples.research.duet.experience.opening.gradual.radius import COUNTS

PROGRAM = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>
constexpr std::uint16_t kEmpty=65535;
""" + COUNTS + r"""
int main() {
    std::uint16_t x[1024]{};
    for (int center=0; center<1024; ++center) {
        auto check=[&](unsigned expected) {
            assert(gate::wide(x,center)==expected);
            assert(gate::from_free(x,center)==expected);
        };
        std::fill_n(x,1024,kEmpty);
        x[center]=0;
        check(0);
        unsigned total=0;
        for (int other=0; other<1024; ++other) if (other!=center) {
            const int dx=std::abs(center%32-other%32);
            const int dy=std::abs(center/32-other/32);
            const bool inside=std::max(std::min(dx,32-dx), std::min(dy,32-dy))<=2;
            x[other]=1;
            check(inside);
            x[other]=kEmpty;
            total+=inside;
        }
        assert(total==24);
        std::fill_n(x,1024,1);
        check(24);
    }
}
"""


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work)/"check"
        subprocess.run(["g++", "-std=c++20", "-O2", "-x", "c++", "-", "-o", exe],
                       input=PROGRAM, text=True, check=True)
        subprocess.run([exe], check=True)
    print("Both radius functions matched every torus center and single-cell offset plus empty and full neighborhoods.")
