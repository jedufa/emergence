"""Small exact examples, rejection checks, and offline expansion evidence."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from random import Random
from struct import pack, pack_into
import sys
import tarfile
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from examples.research.duet.d4.expansion import reachable as q


def masked():
    # The first self-loop has no activating source. The second row stores
    # minus energy, the third takes previous minus current and reverses it.
    b = [0]*q.length(3)
    b[9],b[10],b[22] = 1,-1,-1
    b[31],b[33],b[29] = 1,-1,-2
    return b


def fixture():
    raw = bytearray(265472)
    raw[31936] = 1
    pack_into('<Q',raw,32000,42)
    pack_into('<H',raw,26816,2)
    raw.extend(pack('<i36bi16x3ii2i16x',3,*masked(),0,0,-7,3,2,7,10))
    history = pack('<Qi8i',42,2,7,0,-10,-10,10,0,0,0)
    files = {'entry':bytes(raw),'entry.prior':history,'normal':bytes(265472),'normal.prior':b''}
    row = {name.replace('.','_')+'_sha256':sha256(v).hexdigest() for name,v in files.items()}
    alive = dict(dict.fromkeys(q.FROZEN,0),alive='1',nonempty='1')
    refs = [alive,dict.fromkeys(q.FROZEN,'0')]
    return files,row,refs


def stream(parts):
    raw = BytesIO()
    with tarfile.open(fileobj=raw,mode='w') as archive:
        for name,data in parts:
            member = tarfile.TarInfo('blocks/b01/cases/000000/native/'+name)
            member.size = len(data)
            archive.addfile(member,BytesIO(data))
    raw.seek(0)
    return raw


class Reachable(unittest.TestCase):
    def test_dead_chains_and_overlap(self):
        # Masked inputs can hide either the direct source or its target.
        b = [0]*q.length(6)
        b[9] = b[19] = b[21] = -1
        b[22] = b[33] = -1
        b[36] = b[43] = b[49] = b[47] = 1
        b[52] = b[70] = b[77] = 1
        b[87] = -1
        rows,dead = q.graph(b,6)
        self.assertEqual(dead,{0,1})
        self.assertEqual(q.targets(rows,set()),1<<5)
        self.assertEqual(q.targets(rows,dead),(1<<3)|(1<<5))
        b[0] = 1
        rows,dead = q.graph(b,6)
        self.assertEqual(dead,set())
        self.assertEqual(q.targets(rows,dead),1<<5)

    def test_synthetic_counterexamples(self):
        for index,value in [(0,1),(21,-1),(35,1),(10,0),(33,1),(29,1),(29,0),(22,0)]:
            b = masked()
            b[index] = value
            rows,dead = q.graph(b,3)
            self.assertFalse(q.targets(rows,dead))
        b = masked()
        b[32] = 1  # reverse allele is silent under increasing row order
        rows,dead = q.graph(b,3)
        self.assertEqual(q.targets(rows,set()),0)
        self.assertEqual(q.targets(rows,dead),4)
        with self.assertRaisesRegex(ValueError,'unreachable current'):
            q.states(rows,dead,4,[1,0,0],0,[],0)
        with self.assertRaisesRegex(ValueError,'unreachable prior'):
            q.states(rows,dead,4,[1,-7,-6],7,[(7,1,0,0)],1)
        with self.assertRaisesRegex(ValueError,'private recurrence'):
            q.states(rows,dead,4,[0,-7,0],7,[(7,0,0,0)],1)
        self.assertEqual(q.states(rows,dead,4,[0,-7,1016],7,
                         [(7,0,-1023,-1023),(2000,0,0,0)],2),1)

    def test_pruning_matches_original_screen(self):
        rng = Random(31)
        for n in range(7):
            for _ in range(40):
                b = [rng.choice([-2,-1,0,0,0,1,2]) for _ in range(q.length(n))]
                rows,dead = q.graph(b,n)
                clean = b.copy()
                for j in range(n):
                    for k in dead:
                        if k<j:
                            clean[q.length(j)+9+2*k] = 0
                self.assertEqual(q.targets(rows,dead),q.ledger.targets(clean,n))
                self.assertEqual(q.targets(rows,set()),q.ledger.targets(b,n))
                self.assertEqual(q.targets(rows,dead)&2,q.targets(rows,set())&2)

    def test_reversed_archive_order_and_digests(self):
        files,row,records = fixture()
        def read(parts):
            members = q.stream_members(stream(parts),'b01',q.paths([row]))
            return q.read_frames(members,'b01',[row],records)
        parts = list(reversed(list(files.items())))
        cells = read(parts)
        self.assertEqual(cells[0]['union'],1)
        self.assertEqual(cells[0]['wide'],0)
        self.assertEqual(cells[0]['zero_checks'],3)
        self.assertEqual(cells[1]['alive'],0)
        for cell,ref in zip(cells,records,strict=True):
            q.validate(cell,ref)
        for change in (dict(union=0),dict(unreachable=0),dict(zero_checks=9),dict(masked_rows=0)):
            with self.assertRaises(ValueError):
                q.validate({**cells[0],**change},records[0])
        for bad in (parts[:-1],parts+parts,parts[:-1]+[('entry',files['normal'])],
                    [('normal.prior',b'x')]+parts[1:]):
            with self.assertRaises(ValueError):
                read(bad)
        records[0]['narrow'] = 1
        with self.assertRaisesRegex(ValueError,'frozen ledger'):
            read(parts)

    def test_entry_conditioning(self):
        files,row,records = fixture()
        e,z = [q.census(files[k],files[k+'.prior'],row,k,ref)
               for k,ref in zip(q.PHASES,records,strict=True)]
        result = q.summarize([e,z,z,z,z,z,e,e])
        self.assertEqual(result['founders'],2)
        fixed,moving = (result['arms'][a] for a in q.paired.ARMS)
        for x in (fixed,moving):
            self.assertEqual(x['entry']['assigned'],2)
            self.assertEqual(x['entry']['added_worlds'],1)
            self.assertEqual(x['entrants'],1)
            self.assertEqual(x['among_entrants']['masked']['empty']['empty'],0)
        self.assertEqual(fixed['among_entrants']['union']['present']['empty'],1)
        self.assertEqual(moving['among_entrants']['union']['present']['present'],1)
        self.assertEqual(result['paired']['entry']['masked']['present']['empty'],1)
        with self.assertRaisesRegex(ValueError,'extinction'):
            q.summarize([z,e,e,z])

    def test_public(self):
        report = q.check(q.r.HERE/'data/reachable')
        self.assertEqual(report['founders'],2048)
        self.assertFalse(set(q.COLS)&{'uid','seed','site','slot','alleles','field'})
        for arm in q.paired.ARMS:
            a = report['arms'][arm]
            self.assertEqual(a['entrants']+a['early_loss'],2048)
            for phase in q.PHASES:
                v = a[phase]
                self.assertEqual(v['carrier_worlds']['union']-v['carrier_worlds']['wide'],
                                 v['added_worlds'])


if __name__=='__main__':
    unittest.main()
