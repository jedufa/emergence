"""Integrity checks for the selected history and its withdrawal schedules."""
import csv
import io
from pathlib import Path
import unittest

from examples.research.duet.experience.opening.gradual import audit, cutoff, withdraw

HERE = Path(__file__).resolve().parent


class FollowupTest(unittest.TestCase):
    def test_exact_assignments(self):
        self.assertEqual(len(set(cutoff.CASES)), 16)
        self.assertEqual([c for n,c in cutoff.CASES if n=="SL"],
                         [2400,7200,12000,16800,21600,26400,31200,36000,
                          40800,45600,50400,55200,57600,None])
        self.assertEqual(len(set(withdraw.FIELDS)),9)
        self.assertEqual(withdraw.FIELDS[0],cutoff.SEED)

    def test_wrong_food_and_open_after_switch(self):
        raw = (HERE/"withdrawal/panel.csv").read_bytes()
        rows = list(csv.reader(io.StringIO(raw.decode(),newline="")))[1:]
        self.assertEqual(withdraw.analyze(raw),(HERE/"withdrawal/episodes.csv").read_bytes())
        for i,k,value in ((24,"field","0"),(36,"withdrawn","0"),(36,"admitted","1"),
                          (0,"active","2"),(36,"gather_parents","1")):
            trial = [r[:] for r in rows]
            trial[i][withdraw.HEADER.index(k)] = value
            with self.subTest(i=i,k=k), self.assertRaises(ValueError):
                withdraw.analyze(audit.encode(withdraw.HEADER,trial))

    def test_cutoff_references_and_windows(self):
        raw = (HERE/"timing/panel.csv").read_bytes()
        rows = list(csv.reader(io.StringIO(raw.decode(),newline="")))[1:]
        self.assertEqual(audit.table(list(cutoff.analyze(raw))),(HERE/"timing/episodes.csv").read_bytes())
        for i,k,value in ((0,"history","SL"),(36,"cutoff","0"),(36,"prefix","b"*64),
                          (36*13+24,"decisions","0")):
            trial = [r[:] for r in rows]
            trial[i][cutoff.HEADER.index(k)] = value
            with self.subTest(i=i,k=k), self.assertRaises(ValueError):
                list(cutoff.analyze(audit.encode(cutoff.HEADER,trial)))


if __name__=="__main__":
    unittest.main()
