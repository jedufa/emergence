"""Prospective inheritance proposals must respect sibling Duet reservations."""
from contextlib import redirect_stdout
import io
import unittest

from ..experience import verify_inheritance_studies as study


class Admission(unittest.TestCase):
    def test_pilot_and_expansion_keys(self):
        # First founder and field in the pilot and b01 assignments.
        keys = [1130100413, 1315010749, 1160100749, 1345010671]
        with redirect_stdout(io.StringIO()):
            study.check_proposal(keys, set())  # Historical replay scope.
        with self.assertRaises(ValueError) as error:
            study.check_prospective('\n'.join(map(str, keys)), set())
        self.assertEqual(str(error.exception), 'proposed identifiers already in use '+str(sorted(keys)))
