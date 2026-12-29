"""Synthetic mating records. No population run or private evidence needed."""
from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

from . import native as n


class Reader(TestCase):
    def setUp(self):
        self.header = n.HEADER.pack(n.START+1, 200000, 60, 2)
        self.rows = ((1, 188000, 1023, 0, 68, -200, 190000),
                     (510, 190000, 992, 0, 71, 2, 0))
        self.raw = self.header + b''.join(n.ACTOR.pack(*row) for row in self.rows)

    def decode(self, raw):
        with patch.object(n, 'STOP', n.START+1):
            return list(n._read(BytesIO(raw)))

    def test_signed_actor_and_empty_census(self):
        self.assertEqual(self.decode(self.raw), [(n.START+1, 200000, 60, self.rows)])
        empty = n.HEADER.pack(n.START+1, 200001, 60, 0)
        self.assertEqual(self.decode(empty), [(n.START+1, 200001, 60, ())])

    def test_invalid_framing(self):
        for raw in (b'', self.raw[:-1], self.raw+b'x', n.HEADER.pack(n.START, 1, 60, 0),
                    n.HEADER.pack(n.START+1, 1, 61, 0), n.HEADER.pack(n.START+1, 1, 60, 513)):
            with self.assertRaises(ValueError):
                self.decode(raw)

    def test_birth_interface(self):
        tick = n.START+1
        ordered = ((10, 100, 91, 94), (12, 101, 96, 99))
        raw = b''.join(n.n.PARENTS.pack(tick, *row) for row in ordered)
        self.assertEqual(n._parents(raw), {tick: ordered})
        with self.assertRaisesRegex(ValueError, 'partial birth'):
            n._parents(raw[:-1])
        with self.assertRaisesRegex(ValueError, 'outside'):
            n._parents(n.n.PARENTS.pack(n.START, *ordered[0]))
