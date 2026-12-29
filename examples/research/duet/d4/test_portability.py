"""CPU-free population audit and small synthetic trace checks."""
import json
from pathlib import Path
from struct import pack_into
import tempfile
import unittest

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from examples.research.duet.d4 import portability as p


class Portability(unittest.TestCase):
    def test_scope_and_hazards(self):
        parents, rows = p.inputs()
        self.assertEqual(list(parents), ['discovery', 'replication'])
        self.assertEqual([sum(c == k for c, _ in rows) for k in parents], [7, 8])
        for _, x in rows:
            self.assertEqual(len(p.hazards(x)), 48)
        with self.assertRaises(ValueError):
            p.hazards(dict(rows[0][1], hazards_high='-1'))

    def test_sampling_without_behavior(self):
        frame = bytearray(265472)
        frame[31936:31939] = bytes([255]*3)
        pack_into('<24Q',frame,32000,*range(1,25))
        frame.extend(bytes(28*24))  # two empty strands, counters and zero age
        root = dict(seed='1',entry_active='24')
        sites, donors = p.sample(frame,root)
        self.assertEqual(len(set(sites)),4)
        self.assertEqual(len(set(donors)),16)
        frame[24768:24816] = bytes([30]*48)
        self.assertEqual(p.sample(frame,root),(sites,donors))
        with self.assertRaises(ValueError):
            p.sample(frame,dict(root,entry_active='23'))

    def test_private_contrast_and_terminal_costs(self):
        # Fictional exposure record. Six negative meals leave zero energy.
        def trace(latest=False):
            steps = []
            for t in range(6):
                change = t>=2 and not latest
                opposite = (0 if change else 5) if t>=2 else -1
                steps.append(f'0 4 1 0 5 -4 0 {25-5*t} 100 {int(t<5)} 0 {int(change)} {opposite}'.encode())
            return steps+[b'end 6 0 0 24 6 6 0 6 0 0']

        def read(lines, mode=0, ref=()):
            return p.trial(iter(lines),4,mode,1,0,[127]*6,[b'\1']*2,lambda _:0,bytes(1024),ref)

        x, path = read(trace())
        self.assertEqual((x['eligible'],x['loss_only'],x['gain_only'],x['net']),(4,4,0,-30))
        y, _ = read(trace(True),1,path)
        self.assertEqual((y['eligible'],y['different'],y['diverged']),(4,0,0))
        with self.assertRaises(ValueError):
            read(trace(),1,path)
        for col in (2,3,5,7,9,10,12):
            rows = trace()
            first = rows[0].split()
            first[col] = str(int(first[col])+1).encode()
            rows[0] = b' '.join(first)
            with self.assertRaises(ValueError):
                read(rows)

    def test_population_evidence(self):
        folder = p.r.HERE/'data/portability'
        summary = p.check(folder)
        self.assertEqual(summary,json.loads((folder/'summary.json').read_text()))
        receipt = json.loads((folder/'receipt.json').read_text())
        self.assertEqual(set(receipt), {'parents','design','native','driver','populations','main','alt'})
        for mode in ('main','alt'):
            self.assertEqual(set(receipt[mode]), {'binary','sources','tapes'})
        self.assertFalse({'slot','uid','site','rank','alleles','donor'} & set(p.COLS))
        with tempfile.TemporaryDirectory() as name:
            work = Path(name)
            table = work/'populations.csv'
            table.write_bytes((folder/'populations.csv').read_bytes())
            for key in ('design','native','driver','parents','populations'):
                (work/'receipt.json').write_text(json.dumps({**receipt,key:'invalid'}))
                with self.assertRaises(ValueError):
                    p.check(work)
            rows = p.audit.rows(table)
            for column in ('uid','arrival','alive','travel','eligible','rate'):
                table.unlink()
                p.r.table(table,[{**x,column:'-1'} for x in rows])
                (work/'receipt.json').write_text(json.dumps({**receipt,'populations':p.r.digest(table)}))
                with self.assertRaises(ValueError):
                    p.check(work)


if __name__ == '__main__':
    unittest.main()
