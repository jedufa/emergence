"""Incidents cannot contribute rows to the evidence."""
from copy import deepcopy
from unittest import TestCase
from . import session as s


class SessionTest(TestCase):
    def test_receipt(self):
        session = s.account()
        self.assertEqual(session, s.v.read(s.HERE/'session.json'))
        self.assertEqual(session['structural_pairs_at_5120'], 30)
        self.assertEqual(session['verified']['batches'], 1680)
        self.assertEqual(session['verified']['assignments'], 215040)
        self.assertEqual(len(session['incidents']), 2)

    def test_failures_have_no_results(self):
        for root, name in ((s.HERE, 'half_wc'), (s.scan.HERE, 'seek_415')):
            p = s.v.read(root/'plans'/(name+'.json'))
            failed = s.v.read(root/'attempts'/(name+'.json'))
            s.incident(p, failed)
            for k, value in (('summary', {}), ('export_sha256', 'a'*64), ('retryable', True),
                             ('audit_state', 'verified_complete'), ('native_plan_sha256', 'a'*64)):
                bad = deepcopy(failed)
                bad[k] = value
                with self.assertRaises(ValueError):
                    s.incident(p, bad)
