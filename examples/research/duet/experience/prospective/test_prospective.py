"""Small regressions, without population-scale simulation."""
from pathlib import Path
import subprocess
import pytest

HERE = Path(__file__).resolve().parent
from examples.research.duet.experience.prospective import study


def test_birth_battery(tmp_path):
    exe = tmp_path/"check"
    subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O2",
                    "-DDUET_UNITS=2", HERE/"check.cpp", "-o", exe], check=True)
    subprocess.run([exe], check=True)


def empty(arm):
    result = []
    for part in range(1, 29):
        d = dict.fromkeys(study.HEADER, 0)
        d.update(seed=1, arm=arm, part=part, start=int(part > 1),
                 ticks=int(part == 1), decisions=256*int(part == 1))
        result.append([str(d[k]) for k in study.HEADER])
    return result


def test_lost_origin_and_extra_rows(tmp_path):
    path = tmp_path/"panel.csv"
    with path.open("w") as f:
        writer = study.csv.writer(f)
        writer.writerow(study.HEADER)
        for arm in study.ARMS:
            writer.writerows(empty(arm))
    data = list(study.decode(path, [1]))
    checks = list(study.effects(data))
    assert len(checks) == 4 and all(v["ties"] == v["family_p"] == 1 for v in checks)
    with path.open("a") as f:
        f.write("extra\n")
    with pytest.raises(ValueError, match="extra rows"):
        list(study.decode(path, [1]))


def test_invalid_interventions():
    r = empty("intact")
    r[0][study.HEADER.index("prevented")] = "1"
    with pytest.raises(ValueError, match="intervention"):
        study.validate((1, "intact"), r)
    r = empty("intact")
    r[0][study.HEADER.index("copies")] = "1"
    with pytest.raises(ValueError, match="carrier"):
        study.validate((1, "intact"), r)
    data = {a: study.validate((1, a), empty(a)) for a in study.ARMS}
    data["first"][0]["uid"] = 257
    with pytest.raises(ValueError, match="different births"):
        study.paired(data)


def test_pooled_signed_response():
    data = study.validate((1, "intact"), empty("intact"))
    data[20].update(favors=50, probes=50)
    data[21].update(favors=7, probes=10)
    data[22].update(avoids=3, probes=4)
    data[23].update(favors=1, probes=2)
    data[24].update(avoids=100, probes=100)
    assert study.outcomes(data)["response"] == study.Fraction(5, 16)
