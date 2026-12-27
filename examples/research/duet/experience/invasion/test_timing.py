"""Accounting and inheritance checks without simulating any panel worlds."""
import csv
from pathlib import Path
import subprocess

import numpy as np
import pytest

if __package__:
    from . import timing
else:
    import timing


def test_reciprocal_comparators_and_all_starts():
    data = {arm: {k: np.zeros(2) for k in ("breeders", "net", "frequency", "copies", "founder_credits")}
            for arm in timing.STAGES}
    data["own"].update(breeders=np.array([40, 0]), net=np.array([333, 0]))
    data["delayed"].update(breeders=np.array([49, 0]), net=np.array([310, 0]))
    data["tag_own"]["frequency"][0] = .25
    data["tag_delayed"]["frequency"][0] = .5
    data["rare_delayed"]["frequency"][0] = .75
    data["rare_own"]["frequency"][0] = .125
    d = timing.effects(data)
    assert len(d) == 10
    assert d["pure_delayed_breeders"].tolist() == [9, 0]
    assert d["pure_delayed_net"].tolist() == [-23, 0]
    assert d["rare_delayed_frequency"].tolist() == [.5, 0]
    assert d["rare_own_frequency"].tolist() == [-.375, 0]
    assert d["rare_delayed_above_initial"].tolist() == [.6875, -.0625]


def test_reject_incomplete_and_mismatched_replays(tmp_path):
    p = tmp_path / "fake.csv"
    with p.open("w") as f:
        csv.writer(f).writerow(timing.HEADER)
    with pytest.raises(ValueError, match="complete origins"):
        timing.load(p)
    with pytest.raises(ValueError, match="digest"):
        timing.archive(p)
    rows = [["1070000009", "1080000021", name] + ["0"]*(len(timing.HEADER)-3)
            for name in timing.PURE]
    for r in rows:
        r[timing.HEADER.index("ticks")] = "1"
        r[timing.HEADER.index("decisions")] = "256"
        r[timing.HEADER.index("prev_zero")] = "256"
    timing.validate(0,rows,replay=True)
    rows[0][timing.HEADER.index("copies")] = "1"
    with pytest.raises(ValueError, match="tag accounting"):
        timing.validate(0,rows,replay=True)


def test_separate_locus_and_parent_credits(tmp_path):
    test = tmp_path / "pedigree.cpp"
    test.write_text(r'''
#define main unused_timing_entry
#include "timing.cpp"
#undef main
int main() {
    World w(1080000021u);
    Tag tag(w), other(w);
    assert(tag.pair == other.pair);
    assert(std::count(tag.pair.begin(), tag.pair.end(), 3) == 16);
    tag.pair.resize(4200);
    tag.pair[1] = tag.pair[2] = 3;
    LifecycleEventRow e{};
    e.parent_a_id = 1;
    e.parent_b_id = 2;
    e.agent_id = 257;
    auto key = rng_tick_key(w.header(), 0);
    tag.birth(e, key);
    assert(tag.pair[257] == 3 && tag.founder_credits == 2 && tag.transmitted == 2);
    tag.pair[258] = 1;
    tag.pair[259] = 2;
    e.parent_a_id = 258;
    e.parent_b_id = 259;
    int seen[4][4]{};
    for (unsigned j=260; j<4200; ++j) {
        e.agent_id = j;
        tag.birth(e, key);
        auto circuit = counter_rng32(key, 0x71cf02u, j, 0, 0) & 3u;
        ++seen[circuit][tag.pair.at(j)];
    }
    for (auto& row : seen) for (int v : row) assert(v > 0);
    assert(tag.founder_credits == 2 && tag.credits == 2*3941);
}
''')
    exe = tmp_path / "pedigree"
    subprocess.run(["g++", "-std=c++20", "-O2", "-fno-strict-aliasing", "-I",
                    Path(__file__).parent, test, "-o", exe], check=True)
    subprocess.run([exe], check=True)


def test_terminal_frequency_and_neutral_identity(tmp_path):
    path = tmp_path / "synthetic.csv"
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=timing.HEADER)
        writer.writeheader()
        for i in range(96):
            for name in timing.STAGES:
                x = dict.fromkeys(timing.HEADER, 0)
                x.update(seed=1070000009+i*2113, host=1130000009+i*2153, stage=name,
                         ticks=3600, decisions=10000, prev_zero=10000,
                         births=200, breeders=100, alive=100 if i else 0)
                if name not in timing.PURE:
                    x.update(marked_decisions=1200, founder_credits=24, credits=60,
                             transmitted=40, copies=20 if i else 0, carriers=15 if i else 0)
                writer.writerow(x)
    data = timing.load(path)
    assert data["tag_own"]["frequency"][:2].tolist() == [0, .1]
    assert data["rare_own"]["survival"][:2].tolist() == [0, 1]
    with path.open() as f:
        block = list(csv.reader(f))[1:7]
    block[1][timing.HEADER.index("breeders")] = "99"
    with pytest.raises(ValueError, match="neutral marker"):
        timing.validate(0, block)
