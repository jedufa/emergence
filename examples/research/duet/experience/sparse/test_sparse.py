"""Validate the development placement and the panel accounting, without fresh runs."""
import importlib.util
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("sparse_study", HERE / "study.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
DEV = 1050000013


def fixture(arm, extinct=False):
    """Clock and count fixtures. The live case has no births or deaths."""
    rows = []
    for phase, part in study.stages(arm):
        length = 2400 if phase in ("source", "rise", "flat") else 3600
        risk = 144+part*32 if phase == "rise" else 144 if length == 2400 else 384
        offset = 0 if phase == "source" else 72000 if phase in ("later", "blind", "peak") else 57600
        start = offset + length*(part-1)
        v = dict.fromkeys(study.HEADER, 0)
        v.update(seed=DEV, arm=arm, phase=phase, part=part, hazard=risk)
        if extinct:
            if start:
                v.update(start=29)
            else:
                v.update(ticks=29, decisions=29*256)
        else:
            v.update(start=start, ticks=length, active=256, decisions=length*256,
                     power=256, copied=512, largest=1, silent_power=512)
        rows.append([str(v[k]) for k in study.HEADER])
    return rows


class SparseTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("g++"), "g++ unavailable")
    def test_native_placement_and_policy(self):
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work) / "check"
            subprocess.run(["g++", "-std=c++20", "-O2", "-fno-strict-aliasing", "-DDUET_UNITS=2",
                            HERE / "check.cpp", "-o", exe], check=True)
            subprocess.run([exe], check=True)

    def test_complete_order_and_branches(self):
        self.assertEqual(len(set(study.KEYS)), 48)
        self.assertTrue(all(1951000000 <= k < 1953000000 for k in study.KEYS))
        self.assertEqual([len(list(study.stages(a))) for a in study.ARMS], [56, 28, 28])
        rows = fixture("near")
        study.validate(DEV, "near", rows)
        for solo, count in [(1, 28), (2, 34)]:
            wanted = set(study.stages("near", solo))
            subset = [r for r in rows if (r[2], int(r[3])) in wanted]
            self.assertEqual(len(study.validate(DEV, "near", subset, solo)), count)
        with self.assertRaises(ValueError):
            list(study.stages("far", 2))

    def test_extinction_and_zeros(self):
        worlds = [study.validate(DEV, a, fixture(a, True)) for a in study.ARMS]
        effects = study.individual(*worlds)
        self.assertEqual(len(effects), 16)
        self.assertEqual(effects.pop("source_majority"), -.5)
        self.assertEqual(set(effects.values()), {0.0})
        rows = fixture("near", True)
        rows[-1][study.HEADER.index("births")] = "1"
        with self.assertRaisesRegex(ValueError, "extinction"):
            study.validate(DEV, "near", rows)

    def test_corrupt_forks(self):
        for phase, field, value in [("peak", "start", 57600), ("rise", "hazard", 144),
                                    ("short", "checks", 1), ("hard", "first_birth", 23),
                                    ("later", "adjacent", 9)]:
            with self.subTest(phase):
                rows = fixture("near")
                next(r for r in rows if r[2] == phase)[study.HEADER.index(field)] = str(value)
                with self.assertRaises(ValueError):
                    study.validate(DEV, "near", rows)

    def test_matched_effects(self):
        near, far, recent = [study.validate(DEV, a, fixture(a)) for a in study.ARMS]
        near["peak", 4].update(probes=20, favors=15, avoids=5, breeders=93)
        near["later", 4].update(probes=10, favors=1, avoids=6, breeders=10)
        near["blind", 4].update(active=0)
        near["rise", 4].update(probes=10, favors=10)
        near["rise", 6].update(probes=30, avoids=30)
        effects = study.individual(near, far, recent)
        self.assertEqual(effects["peak_blind"], 1)
        self.assertEqual(effects["peak_later"], 0)
        self.assertEqual(effects["breeders_peak_later"], 83)
        self.assertEqual(effects["choice_peak_later"], 1.)
        self.assertEqual(effects["choice_rise_flat"], -.5)


if __name__ == "__main__":
    unittest.main()
