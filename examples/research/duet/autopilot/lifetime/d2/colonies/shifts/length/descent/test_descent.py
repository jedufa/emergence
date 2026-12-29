"""Finite behavior, physical witnesses and accounting of the two reconstructed cases."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from . import observe,precursors,prior,trials
from .run import HERE,POOLS,archive,driver,source


def rows(filename):
    with (HERE/filename).open() as f:
        return list(csv.DictReader(f,delimiter='\t'))


def transient():
    """Birth can never see a blank. The first signed cue leaves row zero forever."""
    model=observe.length.REFS[0]
    table=[model[0],*model,model[0]]
    actions=[sum(a<<k for k,(a,_,_) in enumerate(row)) for row in table]
    actions[0]|=2
    destinations=[d+1 for row in table for _,low,high in row for d in (low,high)]
    return ''.join(map(str,actions+destinations))


class Behavior(unittest.TestCase):
    def test_scanner(self):
        # Recheck the two observers on every entry, rejected parent and
        # an example with a transient partial action row.
        code=transient()
        self.assertTrue(observe.length.exact(code))
        cases={code:0}
        for item in rows('entries.tsv'):
            cases[item['original']]=-1
            cases[item['child']]=int(item['label'])
        payload=''.join(v+'\n' for v in cases).encode()
        with tempfile.TemporaryDirectory() as folder:
            src=Path(folder)/'observer.cpp'
            exe=Path(folder)/'observer'
            src.write_text('#define main replay_main\n'+driver()+'''
#undef main
int main() {
    std::string text;
    while (std::cin>>text) {
        Genome g;
        for (int j=0;j<56;++j) g.code[j]=text.at(j)-'0';
        std::cout<<descent::behavior(g)<<'\\n';
    }
}
''')
            subprocess.run(['g++','-std=c++17','-I',HERE,src,'-o',exe],check=True)
            data=subprocess.check_output([exe],input=payload)
        self.assertEqual(list(map(int,data.split())),list(cases.values()))
        for value,label in cases.items():
            self.assertEqual(observe.reference(value,None),label)

    def test_blank_controls(self):
        code=transient()
        self.assertEqual(prior.status(code)['once'],1)
        self.assertFalse(prior.coalescing(observe.machine(code)))
        self.assertTrue(prior.coalescing(observe.machine(code),True))
        self.assertEqual(prior.status('1'*8+'0'*48)['once'],0)  # ignores all blanks
        self.assertTrue(prior.coalescing(observe.machine('3'*8+'0'*48)))

    def test_precursor(self):
        traced={r['id']:r for r in rows('descent.tsv') if r['pool']=='9000409'}
        child=traced['25181']
        a=traced[child['prior_edit']]['code']
        b=child['code']
        self.assertEqual(observe.change(a,b),
                         dict(bit=158,state=7,cue=0,kind='no_rise',before=3,after=7))
        self.assertEqual(precursors.physical(a,b,2),'')
        self.assertTrue(precursors.physical(a,b,4))
        self.assertEqual(observe.contrast(a,b)['single'],'')
        self.assertFalse(prior.status(a)['once'])
        self.assertTrue(prior.status(b)['once'])

    def test_costs(self):
        rests=observe.machine('0'*56)
        self.assertEqual(trials.life(rests,[(1,-1)]*64,1,1,0),(-64,1,0))
        eats=observe.machine('7'*8+'0'*48)
        self.assertEqual(trials.life(eats,[(1,12),(-1,-1)],2,1,0),(-24,0,0))


class Evidence(unittest.TestCase):
    def test_histograms(self):
        results=json.loads((HERE/'results.json').read_text())
        terminal=rows('terminal.tsv')
        entries=rows('entries.tsv')
        for pool,stats in zip(POOLS,results,strict=True):
            raw=archive(source.HERE/'ledger',pool)
            self.assertEqual(sha256(raw).hexdigest(),stats['ledger_sha256'])
            group=[r for r in entries if int(r['pool'])==pool]
            counts=Counter(r['root'] for r in terminal if int(r['pool'])==pool)
            self.assertEqual(sum(counts.values()),stats['terminal'])
            self.assertEqual(sum(int(r['members']) for r in group),stats['carriers'])
            self.assertEqual(sum(int(r['exits']) for r in group),stats['exits'])
            for item in group:
                self.assertEqual(counts[item['id']],int(item['final']))

    def test_five_focal_lives(self):
        first={str(r['first']) for r in json.loads((HERE/'results.json').read_text())}
        selected=[r for r in rows('entries.tsv') if r['id'] in first or int(r['final'])]
        self.assertEqual(len(selected),5)
        for row in selected:
            self.assertEqual(int(row['edge_uses']),0)
            self.assertFalse(row['first'])
            self.assertEqual(int(row['bound']),1)

    def test_actual_first_difference(self):
        ticks=[r for r in rows('ticks.tsv') if r['id']=='25181']
        index={int(r['tick']):r for r in ticks}
        self.assertEqual(len(ticks),331)
        self.assertEqual([int(index[t]['cue']) for t in range(12318,12323)],[0]*5)
        self.assertEqual([int(index[t]['dest']) for t in range(12318,12323)],[7]*5)
        first=next(r for r in ticks if r['advantage'])
        self.assertEqual((first['tick'],first['eat'],first['parent_eat'],first['advantage']),
                         ('12323','0','1','9'))

    def test_descendants(self):
        copies=rows('descendants.tsv')
        positions={(r['pool'],r['id']) for r in copies}
        self.assertEqual(len(positions),len(copies))
        for pool in POOLS:
            direct=[r for r in copies if int(r['pool'])==pool and int(r['path'])]
            changed=[r for r in direct if r['first']]
            self.assertEqual(len(changed),{9000263:28,9000409:105}[pool])
            self.assertTrue(all(r['compressed']=='preserved' for r in changed))
            self.assertTrue(all(int(r['advantage']) in (-9,-7,7,9) for r in changed))

    def test_paired_tapes(self):
        for name in ('utility.tsv','earlier.tsv'):
            panel=rows(name)
            for pool in POOLS:
                count=4*sum(roll>=0 for tape in trials.tapes(pool) for _,roll in tape)
                group=[r for r in panel if int(r['pool'])==pool]
                self.assertEqual({int(r['returns']) for r in group},{count})
                for r in group:
                    diff=int(r['child_net'])-int(r['parent_net'])
                    self.assertEqual(round(diff/int(r['lives']),6),float(r['energy']))

    def test_self_loops_and_restoration(self):
        for r in rows('terminal.tsv'):
            state=6 if int(r['pool'])==9000263 else 7
            table=observe.machine(r['code'])
            self.assertEqual(table[state][1][1],state)
        changes={int(r['id']):r for r in rows('descent.tsv') if r['pool']=='9000409'}
        for i,old,new in [(573150,2,6),(663508,6,2),(680776,6,2)]:
            edge=changes[i]
            self.assertEqual(int(edge['bit']),56)
            self.assertEqual((int(edge['before']),int(edge['after'])),(old,new))
