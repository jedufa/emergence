"""Contract checks for the two paired panels and the lazy random field."""
from copy import deepcopy
from fractions import Fraction

import pytest

from examples.research.duet.experience.aperiodic import audit, cross, study


def extinct(header, arm, schedule):
    # A primary death at the very first step followed by scheduled empty rows.
    rows = []
    for phase, part in schedule:
        record = dict.fromkeys(header, 0)
        record.update(seed=1, phase=phase, part=part, start=int(bool(rows)))
        record[header[1]] = arm
        if not rows:
            record.update(ticks=1, decisions=256)
        rows.append(list(map(str, record.values())))
    return rows


def test_masked_denominator_and_forks():
    rows = extinct(study.HEADER, "masked", study.schedule("masked"))
    data = study.validate((1, "masked"), rows)
    assert len(data) == 44
    assert study.response(data) == 0
    for corrupt in (rows[:-1], rows+[rows[-1]], rows[:-1]+[rows[-2]]):
        with pytest.raises(ValueError):
            study.validate((1, "masked"), corrupt)
    for name in ("active", "ticks", "altered", "checks", "births"):
        corrupt = deepcopy(rows)
        corrupt[24][study.HEADER.index(name)] = "1"
        with pytest.raises(ValueError):
            study.validate((1, "masked"), corrupt)


def test_same_sources_and_eligibility():
    original = extinct(study.HEADER, "masked", study.schedule("masked"))
    panel = {(1, "masked"): study.validate((1, "masked"), original)}
    rows = extinct(cross.HEADER, "two", cross.schedule("both"))
    data = cross.validate((1, "two"), rows, reference=panel)
    assert len(data) == 32
    assert cross.response(data) == 0
    assert not any(cross.contrasts(data, data).values())
    for name in cross.PROBES:
        corrupt = deepcopy(rows)
        corrupt[21][cross.HEADER.index(name)] = "1"
        with pytest.raises(ValueError, match="matched decisions"):
            cross.validate((1, "two"), corrupt)
    panel[1, "masked"]["source", 1]["decisions"] = 255
    with pytest.raises(ValueError, match="diverges"):
        cross.validate((1, "two"), rows, reference=panel)


def test_matched_direction_is_paired_by_origin():
    def case(name):
        data = {(t, 4): {"active": int(t == name)} for t in cross.ORDER}
        for i in [22, 23, 24]:
            data["source", i] = dict(older_only=int(name == "two"),
                                     newer_only=int(name == "one"), eligible=2)
        return data

    one, two = case("one"), case("two")
    assert cross.contrasts(one, two) == dict(one_future=1, two_future=1, matched=2,
                                              preference_shift=1, older_two=Fraction(1, 2),
                                              newer_one=Fraction(1, 2))
    assert cross.contrasts(two, one)["matched"] == -2


def test_calendar_matches_dense_reference():
    rows = list(audit.calendar([1050000013]))
    assert len(rows) == 5
    for r in rows:
        prior = r["phase"].startswith("mild")
        one = r["phase"].endswith("one")
        assert abs(r["risk"] - (144 if prior else 384)/1024) < 0.02
        assert abs(r["lag1"] - (0.875 if one else 0.20)) < 0.03
        assert abs(r["lag2"] - (0.875**2 if one else 0.85)) < 0.03
        base = (144 if prior else 384)/1024
        assert abs(r["pn_risk"] - (4*base+(28 if one else 1))/32) < 0.03
        assert abs(r["np_risk"] - (4*base+(0 if one else 27))/32) < 0.03


def test_common_inputs_separate_earlier_and_recent_effects():
    from examples.research.duet.experience.aperiodic import garden

    rows = [["1", "two", tag, "1", "48", "48", "48", "0", "0"]
            for tag in garden.BACKGROUNDS]
    earlier = garden.validate((1, "two"), rows, 1)
    assert earlier["own"] == dict(earlier=1, recent=0, preference=1)
    for row in rows:
        row[6], row[7] = "0", "48"
    recent = garden.validate((1, "two"), rows, 1)
    assert recent["fixed"] == dict(earlier=0, recent=1, preference=-1)
    outcome = garden.contrasts(recent, earlier)
    assert outcome["preference_shift"] == outcome["fixed_shift"] == 2
    assert min(outcome.values()) == 1
    with pytest.raises(ValueError, match="invalid assay counts"):
        garden.validate((1, "two"), rows, 2)
    rows[0][5] = "49"
    with pytest.raises(ValueError, match="invalid assay counts"):
        garden.validate((1, "two"), rows, 1)


def test_duration_midrank_fisher_and_ties():
    from examples.research.duet.experience.aperiodic import duration

    assert duration.ranks([2, 4, 4, 8]) == [-3, 0, 0, 3]
    assert duration.correlation([1, 1], [1, 2], test=True) == (None, 1)
    assert duration.correlation([1, 2, 2, 3], [3, 2, 2, 1]) == (-1, None)
    group = [1]*5+[0]*5
    assert duration.fisher(group, group)["p"] == 2/252
    assert duration.fisher([0]*10, group)["p"] == 1
    assert duration.paired([0, 0, 0])["p"] == 1
    assert duration.paired([1, 2, 3, 4, 0])["p"] == 0.125


def test_mixed_signs_follow_the_designated_component(tmp_path):
    import csv
    from examples.research.duet.experience.aperiodic import parts

    path = tmp_path/"example.csv"

    def write(which, corrupt=False):
        with path.open("w", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(parts.HEADER)
            for key in parts.schedule():
                group, k, h, m = key
                for width in range(6):
                    out.writerow([*key, width, *([0]*7)])
                perturb = int(corrupt and group == "mixed")
                reference = parts.REFERENCE[h if which == "hidden" else m]
                out.writerow([*key, 6, 512, 6144-perturb, 6144, *reference])

    for component in ("hidden", "motor"):
        write(component)
        evidence = parts.summarize(path)
        assert evidence["by_hidden"] == (component == "hidden")
        assert evidence["by_motor"] == (component == "motor")
    write("hidden", corrupt=True)
    with pytest.raises(ValueError, match="motor edit changed hidden signs"):
        parts.summarize(path)


def test_same_recipients_before_both_transfer_futures():
    from examples.research.duet.experience.aperiodic import transfer

    rows = [[str(transfer.SEED), "one", mode, str(trial), phase, str(part),
             *(["0"]*(len(transfer.HEADER)-6))]
            for mode, trial, phase, part in transfer.schedule()]
    rows[23][6] = rows[24][6] = "3"
    rows[28][6] = "2"
    with pytest.raises(ValueError, match="invalid transfer probe"):
        transfer.validate("one", rows)
