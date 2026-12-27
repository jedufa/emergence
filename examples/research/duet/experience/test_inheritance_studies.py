"""Small regressions for the cross-study identifier check."""
import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

from examples.research.duet.experience import verify_inheritance_studies as study


class Proposal(unittest.TestCase):
    def test_schedules(self):
        with redirect_stdout(io.StringIO()):
            used = study.assignments()
        self.assertIn(3920000071,used)
        self.assertIn(3949000011+11*81919,used)
        self.assertIn(3950000034+16249*511,used)

    def test_reject_collisions(self):
        with tempfile.TemporaryDirectory() as work,redirect_stdout(io.StringIO()):
            path = Path(work)
            (path/'history.csv').write_text('seed,new_field,other\n3,5,7\n')
            for keys in ([],[2,2],[11],[3],[5],[2**32],[-1]):
                with self.assertRaises(ValueError):
                    study.check_proposal(keys,{11},path)
            study.check_proposal([7,13],{11},path)
