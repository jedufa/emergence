"""Synthetic frames, archive and aggregate checks. No simulator or panel needed."""
from hashlib import sha256
from io import BytesIO
from struct import pack
import tarfile
import unittest

from . import alternating as a


def twin(s=1):
    b = [0]*22
    b[0] = b[10] = b[7] = b[17] = s
    b[9] = b[21] = -1
    return b


def frame():
    data = bytearray(265472)
    data[31936] = 1
    return data+pack('<i22bi16xiii', 2, *twin(), 0, 0, 0, 0)


def tape(parts):
    stream = BytesIO()
    with tarfile.open(fileobj=stream, mode='w') as archive:
        for name, data in parts:
            info = tarfile.TarInfo('blocks/b01/cases/000000/native/'+name)
            info.size = len(data)
            archive.addfile(info, BytesIO(data))
    stream.seek(0)
    return stream


class Alternating(unittest.TestCase):
    def test_strict_and_wider(self):
        x = a.matches(twin(), [6, 6])
        self.assertEqual(x, dict(rows=2, any=True, pair=True, positive_pair=True,
                                 same_motor_pair=True))
        with self.assertRaisesRegex(ValueError, 'states'):
            a.matches(twin(), [6, 7])
        b = twin(-1)
        b[15] = 1
        x = a.matches(b, [-4, -4])
        self.assertTrue(x['pair'])
        self.assertFalse(x['positive_pair'] or x['same_motor_pair'])
        b[0] = b[7] = 1
        self.assertFalse(a.matches(b, [4, -4])['pair'])
        self.assertEqual(a.matches(b, [4, -4])['rows'], 2)
        for index, value in ((10, 0), (19, 1), (21, 1), (21, 0), (17, 0)):
            b = twin()
            b[index] = value
            self.assertEqual(a.matches(b, [0, 0])['rows'], 1)
        b = twin()+[0]*14
        b[22], b[29], b[35] = 1, 1, -1
        self.assertEqual(a.matches(b, [0]*3)['rows'], 3)
        self.assertFalse(a.matches(b, [0]*3)['pair'])

    def test_archive_coverage_and_hashes(self):
        end = bytes(265472)
        entry = frame()
        rows = [dict(entry_sha256=sha256(entry).hexdigest(), normal_sha256=sha256(end).hexdigest())]
        records = [dict(alive=x, nonempty=x, wide=0) for x in (1, 0)]
        valid = [('normal', end), ('entry.prior', b'unused'), ('entry', entry)]
        def read(parts):
            return a.read_frames(tape(parts), 'b01', rows, records)
        self.assertEqual(read(valid)[0][0]['pair'], 1)
        for parts in (valid[:-1], valid+valid, valid[:2]+[('entry', end)]):
            with self.assertRaises(ValueError):
                read(parts)
        records[0]['wide'] = 1
        with self.assertRaisesRegex(ValueError, 'comparator'):
            read(valid)

    def test_conditional_and_all_starts(self):
        def cell(n, k):
            return dict(alive=n, **dict.fromkeys(a.SCREENS, k))
        empty, none, half, all_ = cell(0, 0), cell(4, 0), cell(4, 2), cell(1, 1)
        data = a.summarize([(half, all_), (none, empty), (empty, empty), (none, all_),
                            (all_, half), (half, cell(6, 3))])
        first = data['arms']['combined']
        self.assertEqual(first['changes']['pair']['survivor_share'], dict(rise=1, tie=0, fall=1))
        self.assertEqual(first['normal']['all_carriers']['pair'], 1)
        self.assertEqual(data['static_to_moving']['entry']['pair']['empty']['absent'], 1)
        self.assertEqual(a.combine([data, data])['arms']['combined']['entry']['alive'], 10)
        zero = a.summarize([(empty, empty)]*2)
        counts = zero['static_to_moving']['normal']['pair']
        self.assertEqual(counts['empty']['empty'], 1)
        self.assertEqual(sum(sum(row.values()) for row in counts.values()), 1)
        self.assertTrue(all(set(row) == set(a.STATES) for row in counts.values()))
        with self.assertRaisesRegex(ValueError, 'extinction'):
            a.summarize([(empty, none)]*2)
