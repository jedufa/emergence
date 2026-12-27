"""Cohort and decision-accounting tests, independent of successful worlds."""
from pathlib import Path
import subprocess
import pytest

from examples.research.duet.experience.prospective import assembly

HERE = Path(__file__).resolve().parent


def test_all_assembly_classes(tmp_path):
    exe = tmp_path/"check"
    subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O2",
                    "-DDUET_UNITS=2", HERE/"check_assembly.cpp", "-o", exe], check=True)
    subprocess.run([exe], check=True)


def test_combination_and_site_constraints():
    example = dict.fromkeys(assembly.CONTEXT, 0)
    example.update(born_child=258, born_pa=1, born_pb=2, born_step=1, born_b=1,
                   born_score01=1, balance=56, harvest=6, tick=8, gain1=5)
    window = {"start": 0, "ticks": 2400}
    assembly.check_context(example, window, 2)
    for change in (dict(gain4=5), dict(gain1=0), dict(born_score11=3),
                   dict(born_parent_a=2), dict(born_pb=1), dict(site=1024),
                   dict(tick=9), dict(balance=2)):
        with pytest.raises(ValueError):
            assembly.check_context(example | change, window, 2)


def test_reconcile_group_counts():
    study = assembly.study
    rows = []
    for i in range(1, 29):
        d = dict.fromkeys(assembly.HEADER, 0)
        d.update(seed=1, arm="intact", part=i, start=int(i > 1),
                 ticks=int(i == 1), decisions=256*int(i == 1))
        rows.append([str(d[k]) for k in assembly.HEADER])
    ref = [[r[assembly.HEADER.index(k)] for k in study.HEADER] for r in rows]
    baseline = study.validate((1, "intact"), ref)
    grouped, first, witness = assembly.validate(1, rows, baseline)
    assert len(grouped) == 28 and first is witness is None
    for field in ("both", "founder_living", "decisions", "parental_probes", "born_a"):
        derived = [r.copy() for r in rows]
        derived[0][assembly.HEADER.index(field)] = "1"
        with pytest.raises(ValueError):
            assembly.validate(1, derived, baseline)
