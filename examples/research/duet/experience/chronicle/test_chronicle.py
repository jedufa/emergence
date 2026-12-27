"""Small trace tests and one old development trajectory. No new origins."""
import pytest
from examples.research.duet.experience.chronicle import replay as r
from examples.research.duet.experience.memory import unbroken


def test_pinned_origin_order_and_measurements():
    assert [s for s,_ in r.origins()]==[key[0] for key in unbroken.cases()]
    assert r.HEADER==unbroken.HEADER
    assert list(r.STAGES)==[s for s in unbroken.STAGES if s.startswith(("source","hard"))]


def test_event_decode_and_reused_slot():
    death=r.EVENT.pack(19,1<<48,1,0,0,1,456,1,0)
    birth=r.EVENT.pack(19,2<<48,4,2,3,2,456,1,0)
    slots=[1,2,3]
    live=set(slots)
    assert r.check_events(death+birth,slots,live,19,20,4)==5
    assert slots==[4,2,3] and live=={2,3,4}
    for data in (birth+death,death+death,death+birth[:-1]+b"x"):
        with pytest.raises(ValueError):
            r.check_events(data,[1,2,3],{1,2,3},19,20,4)


def test_invalid_choice_and_noncomparison():
    x="source_choice 88 4 0 34 1 1 1 -1 4 45 39 -5 0 5 0".split()
    r.check_firsts([x],90)
    for i,val in [(1,"90"),(8,"1"),(11,"40"),(13,"5"),(14,"0"),(15,"1")]:
        with pytest.raises(ValueError):
            r.check_firsts([x[:i]+[val]+x[i+1:]],90)


def test_full_development_episode(tmp_path):
    key=(1050000013,"24165fc77622d22832523d546edbd3cc074d2159116c2d2566b989e81627e450")
    tape=tmp_path/"tape"
    result=r.episode(r.build(tmp_path),-1,key,tape)
    windows,firsts,history,check=result
    assert len(history)==29 and history[-1][1:3]==[72000,512]
    assert check[3]=="f3142d9140c923cee60af86ae5ef84525e6f3bab8c83f0589770d7f94f7c7e7c"
    assert {v[0]:int(v[1]) for v in firsts}=={
        "birth":12,"mutation":12,"delta":2758,"oriented":5292,
        "parent":4964,"source_choice":5279,"hard_choice":57602}
    with tape.open("r+b") as f:
        f.seek(4096+265472)
        f.write(b"x")  # Circuit state of founder slot zero.
    with pytest.raises(ValueError,match="nonblank"):
        r.ledger(windows,tape)
