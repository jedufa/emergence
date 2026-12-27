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
