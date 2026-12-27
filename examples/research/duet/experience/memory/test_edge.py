import numpy as np
from examples.research.duet.experience.memory import edge


def test_matched_reference_and_long_challenge():
    assert len(set(edge.cases()))==96
    assert len(set(x for row in edge.cases() for x in row[:2]))==192
    assert len(edge.STAGES)==34
    d={k:dict(alive=np.array([0]),breeders=np.array([0])) for k in edge.STAGES}
    d["6"]["alive"][0]=20
    d["own"]["alive"][0]=10
    d["same"]["breeders"][0]=2
    a=edge.effects(d)
    assert a["early"][0]==a["survival"][0]==1
    assert a["breeders"][0]==-2
