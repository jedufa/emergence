"""Selection rule and independent chromosome decoding."""
from examples.research.duet.experience.prospective import family


def test_pre_shock_choice():
    records = [(10, [], None, None), (11, [], None, {"tick": 57601}),
               (12, [], None, {"tick": 57400}), (13, [], None, {"tick": 50100})]
    assert family.choose(records[:2]) is None
    assert family.choose(records) == (12, {"tick": 57400})


def test_complementary_strands():
    strands = {(i, j): (2, [0]*22) for i in range(2) for j in range(2)}
    strands[0, 0][1][0] = 1
    other = strands[1, 1][1]
    other[10] = 1
    other[19] = -1
    other[17] = 1
    assert family.circuit(strands, 1, [51, 56]) == ([56, 5], 0, 96)
    assert family.circuit(strands, 1, [63, 56]) == ([56, -7], 0, -96)
    for i in (0, 2, 3, 4, 5):
        assert family.circuit(strands, i, [51, 56]) == family.circuit(strands, i, [63, 56])
