from pathlib import Path
import hashlib
import pytest
from examples.research.duet.experience import demo, verify_memory as verify
from examples.research.duet.experience.memory import acquire


def test_reproduction_inputs():
    assert demo.HEADER==acquire.HEADER
    assert len(set(demo.fingerprints()))==96
    for i in range(96):
        assert demo.keys(i)==acquire.seeds(i)[:2]
    with pytest.raises(ValueError):
        demo.record(1,[b"truncated",b"data"])
    with pytest.raises(ValueError):
        demo.keys(96)


def test_archive(tmp_path):
    p=tmp_path/"counts.csv"
    file=tmp_path/"SHA256SUMS"
    p.write_text("ticks,births,breeders,mutations\n0,0,0,0\n")
    digest=hashlib.sha256(p.read_bytes()).hexdigest()
    file.write_text(f"{digest}  counts.csv\n")
    assert verify.integrity(tmp_path)==verify.check_zero_ticks(p)==1
    p.write_text("ticks,births,breeders,mutations\n0,1,0,0\n")
    with pytest.raises(ValueError):
        verify.check_zero_ticks(p)
    with pytest.raises(ValueError):
        verify.integrity(tmp_path)
    file.write_text(f"{digest}  {Path(__file__).resolve()}\n")
    with pytest.raises(ValueError):
        verify.integrity(tmp_path)


def test_disjoint(tmp_path):
    def generate(start):
        p=tmp_path/str(start)
        p.write_text("seed,host\n"+"".join(f"{i},{i+96}\n" for i in range(start,start+96)))
        return p
    a,b=generate(100),generate(300)
    assert verify.identities(dict(a=a,b=b))==384
    with pytest.raises(ValueError):
        verify.identities(dict(a=a,b=generate(180)))


def test_survivor_update_check(tmp_path):
    p=tmp_path/"metrics.csv"
    # Two independent branches both inherit the same two survivors.
    p.write_text("seed,stage,decisions,alive,births,steady,changed\n"
                 "7,source1,256,2,0,1,1\n7,hard1,2,0,0,0,0\n"
                 "7,repeat1,2,3,1,0,2\n7,repeat2,3,2,0,2,0\n")
    assert verify.check_updates(p)==1
    p.write_text(p.read_text().replace("repeat2,3,2,0,2,0","repeat2,3,2,0,1,0"))
    with pytest.raises(ValueError):
        verify.check_updates(p)


def test_numbered_silent_branch_is_a_continuation(tmp_path):
    p=tmp_path/"metrics.csv"
    p.write_text("seed,stage,decisions,alive,births,steady,changed\n"
                 "7,source1,256,500,244,256,0\n7,s1_start,256,0,0,0,0\n"
                 "7,s1,0,0,0,0,0\n")
    assert verify.check_updates(p)==1
