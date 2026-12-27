"""Small integration and falsification checks for the birth-gain pilot."""
import csv
from pathlib import Path
import subprocess
import tempfile
import unittest

if __package__:
    from . import study, score
else:
    import study
    import score


class BirthGainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        cls.keys = [1050000013, 3300000041, 3300524377, 3301343652]
        exe = cls.folder/"world"
        study.compile_model(exe)
        study.run(cls.folder, exe, cls.keys)

    def test_gain_checks_and_witness(self):
        origins, counts = score.review(self.folder, keys=self.keys)
        effects, _ = score.summaries(origins, counts)
        self.assertEqual(len(origins), 16)
        self.assertEqual(len(effects), 12)
        skipped = origins[-5]
        self.assertEqual((skipped["target"], skipped["births"]), (0, 5))
        control, low, high, single = origins[-4:]
        self.assertEqual([r["grandchild"] for r in (control, low, high, single)], [0, 0, 1, 1])
        self.assertEqual((single["target"], single["target_parent"]), (257, 1))
        self.assertEqual(single["nondefault_births"], 1)
        self.assertEqual((high["copies"], single["copies"]), (1, 0))

    def test_one_child(self):
        exe = self.folder/"witness"
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O3",
                        "-DDUET_UNITS=2", study.HERE/"witness.cpp", "-o", exe], check=True)
        lines = subprocess.check_output([exe], text=True).splitlines()
        choices = [{k: int(v) for k,v in r.items()} for r in csv.DictReader(lines)]
        self.assertEqual([r["step"] for r in choices if r["child"]], [73, 81, 97])
        self.assertEqual(len(choices), 130)
        self.assertEqual(choices[71]["before"], 68)
        self.assertTrue(all(r["at_32"] == 0 for r in choices))
        self.assertEqual(sum(r["action"] == 5 for r in choices[:72]), 20)
        self.assertEqual(sum(r["intake"] for r in choices[:72]), 60)

    def test_reject_bad_transmissions(self):
        events = [r for r in score.load(self.folder/"births.csv", study.EVENTS)
                  if r["seed"] == self.keys[-1] and r["rate"] == 512]
        window = next(r for r in score.load(self.folder/"windows.csv", study.WINDOWS)
                      if r["seed"] == self.keys[-1] and r["rate"] == 512)
        for key in ("roll", "gain", "proposal", "donor", "child"):
            bad = [*events[:-1], dict(events[-1], **{key: events[-1][key]+1})]
            with self.subTest(field=key), self.assertRaises(ValueError):
                score.analyze(window, bad)
        with self.assertRaises(ValueError):
            score.analyze(window, events[:-1])
        with self.assertRaises(ValueError):
            score.review(self.folder, keys=self.keys[1:])


if __name__ == "__main__":
    unittest.main()
