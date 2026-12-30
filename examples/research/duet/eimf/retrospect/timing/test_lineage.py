"""The intervention changes only inherited edits in the introduced family."""
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from ...records import encode, seal
from . import fresh, lineage


class Lineage(unittest.TestCase):
    def test_equal_weight_by_pair(self):
        same = [0]*19
        win = [0]*19
        win[3] = 3
        loss = [0]*19
        loss[9] = 50
        normal = [dict(donor=n, trials=[same]*32) for n in (1, 2)]
        held = [dict(donor=1, trials=[win]*32), dict(donor=2, trials=[same]*16+[loss]*16)]
        result = lineage.compare(normal, held, 3, slice(None))
        self.assertEqual(result['held'], dict(edited=32, parent=16, matched=64))
        self.assertEqual(result['change']['mean'], 0.25)
        self.assertEqual(result['change']['se'], 0.75)
        with self.assertRaises(ValueError):
            lineage.compare(normal, held[::-1], 3, slice(None))
        held[-1]['trials'].pop()
        with self.assertRaises(ValueError):
            lineage.compare(normal, held, 3, slice(None))

    def test_require_exact_input(self):
        with TemporaryDirectory() as work:
            path = Path(work)/'fresh.json'
            path.write_bytes(encode(seal('retrospect.fresh', dict(pairs=[]))))
            with self.assertRaisesRegex(ValueError, 'pinned'):
                lineage.build(path)
            with self.assertRaises(ValueError):
                lineage.build(path, jobs=9)
            with self.assertRaises(ValueError):
                lineage.change(path, 'absent', 'new')

    @unittest.skipUnless(shutil.which('c++'), 'C++17 required')
    def test_silent_table_and_undo(self):
        with TemporaryDirectory() as work:
            binary, _ = lineage.helper(Path(work))
            saved = fresh.decode(fresh.capture(binary, 1), 1)
            # Exercise the inserted condition against simultaneous divisions.
            probe = Path(work)/'pair'
            subprocess.run(['c++', '-std=c++17', '-x', 'c++', '-', '-o', probe],
                           cwd=work, input=DIVISIONS, text=True, timeout=120, check=True)
            subprocess.run([probe], check=True, timeout=10)
        self.assertEqual(len(saved['trials']), 32)
        lineage.validate(saved, saved)
        for column, message in [(1, 'tracker'), (12, 'silent'), (18, 'undo')]:
            copy = dict(saved, trials=[row[:] for row in saved['trials']])
            copy['trials'][-1][column] += 1
            with self.assertRaisesRegex(ValueError, message):
                lineage.validate(saved, copy)


DIVISIONS = """
#include "source.hpp"
#define main test_driver
#include "trial.cpp"
#undef main
int main() {
    // Find a tape with valid edits for both parents. Each gathers a good
    // meal at energy 127. Only the first belongs to the introduced family.
    for (int seed=0; seed<1000; ++seed) {
        auto a=Streams::archived(seed), b=a;
        auto cues=a.food;
        Pool pool;
        pool.live=2;
        for (auto& x:pool.cells) x.energy=0;
        for (int j=0; j<2; ++j) {
            pool.cells[j]={duplicate(7,7,0),2*cues(2)-1,0,0,127};
            cues(5);
            pool.ids[j]=j+1;
        }
        pool.marks[0]=kin;
        Pool other=pool;
        Batch normal{}, protected_line{};
        hold_family=false;
        decide(pool,a,normal,nullptr);
        if (pool.counts.edits!=2) continue;
        hold_family=true;
        decide(other,b,protected_line,nullptr);
        assert(a.state()==b.state());
        assert(normal.nk==2 && protected_line.nk==2 && other.counts.edits==1);
        assert(protected_line.kids[0].cell.g==pool.cells[0].g);
        assert(normal.kids[0].cell.g!=pool.cells[0].g);
        assert(fields(protected_line.kids[1].cell)==fields(normal.kids[1].cell));
        return 0;
    }
    return 1;
}
"""
