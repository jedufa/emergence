"""Synthetic exercise of static casebooks, controls and focused repeat comparisons."""
from __future__ import annotations

import base64
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from why_desk.render import render

HERE=Path(__file__).resolve().parent


def fixture(size=3,historical=False,quiet=False):
    cases=[]
    for i in range(size):
        hit=not quiet and i%3!=2
        stable=hit and i%3==0
        ends=dict(sham=17,reserve=0 if stable else 16,cancel=0 if hit else 14,extra=14)
        repeats=[]
        if hit:
            ends.update(escrow=0,refund=20,pay_a=10,pay_b=9,refund_a=0,refund_b=10,
                        no_mating=0,no_mating_b=8,no_mating_a=9,rest=0,rest_at_121=14,
                        no_mating_b_at_124=0,another_probe=2)
            common={k:ends[k] for k in ('sham','reserve','cancel','extra','escrow','refund')}
            repeats=[dict(field=95,ends=common,match=True),
                     dict(field=96,ends=dict(common,sham=0),match=False),
                     dict(field=97,ends=dict(common,cancel=17),match=False),
                     dict(field=98,ends=dict(common,rest=14),match=True)]
        cases.append(dict(seed=110+i,group='transmitted',event=dict(uid=220+i,tick=113+i,
            a=31,b=42,copies=0,pedigree=11,energy_a=78,energy_b=80,site=12),
            ends=ends,hit=hit,stable=stable,classification='test fixture',
            headline='Synthetic test only',evidence=['Observation 1','Observation 2'],limits=['A limit'],
            next='What comes next?',timeline=[dict(tick=40,text='Synthetic event')],repeats=repeats,
            ref='local/example.json'))
    return dict(version=1,historical=historical,label='Historical regression' if historical else 'Fresh worlds',
                cases=cases,summary=dict(starts=500,entrants=100,survivors=96,origins=size,logged=304,eligible=201,
                screened=len(cases),hits=sum(c['hit'] for c in cases),followups=552,ticks=2232,decisions=55555))


def add_relays(c):
    c['relays']=dict(sensors=[dict(parent='a',paid='sham',free='refund_a'),
                              dict(parent='b',paid='pay_b',free='reserve')],
                     matings=[dict(parent='b',base='reserve',tick=1976,control=1975,mate=721,child=803)],
                     repeat=['reserve_bar_b_at_1976','refund_a_sense_a'])
    c['ends'].update(sham_sense_a=3,refund_a_sense_a=22,pay_b_sense_b=8,reserve_sense_b=4,
                     reserve_bar_b_at_1975=0,reserve_bar_b_at_1976=52)
    c['repeats'][0]['ends'].update(reserve_bar_b_at_1976=18)
    c['repeats'][1]['ends'].update(refund_a=11,refund_a_sense_a=0)


class Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids=set()
        self.scripts=0
        self.stack=[]
    def handle_starttag(self,tag,attrs):
        attr=dict(attrs)
        if 'id' in attr:
            if attr['id'] in self.ids:
                raise ValueError('duplicate id')
            self.ids.add(attr['id'])
        if tag=='script': self.scripts+=1
        if tag in ('form','img','iframe','object','link','embed') or any(k.startswith('on') for k in attr):
            raise ValueError('unsafe tag or event')
        if 'href' in attr and not attr['href'].startswith('#'):
            raise ValueError('external link')
        if tag not in ('meta','input','br','hr'): self.stack.append(tag)
    def handle_endtag(self,tag):
        if self.stack.pop()!=tag: raise ValueError('mismatched tag')


class Notebook(unittest.TestCase):
    def test_histories_and_controls(self):
        for historical in (True,False):
            obj=fixture(historical=historical)
            page=render(obj)
            self.assertIn(obj['label'],page)
            self.assertEqual(page.count('<article id='),3)
            self.assertIn('2 of 4 repeated',page)
            self.assertIn('Newborn must rest · tick 121 only',page)
            self.assertIn('Remove, only A pays',page)
            self.assertIn('another probe',page)
            self.assertRegex(page, r'Remove, only A pays</th>\s*<td>10</td><td>Remove, both pay</td>')
            self.assertRegex(page, r'Remove, only B pays</th>\s*<td>9</td><td>Remove, both pay</td>')
            self.assertIn('What comes next?',page)
            self.assertIn('synthetic event',page.lower())
            self.assertIn('Survival switches between reusing and reserving',page)
            self.assertIn('A limit',page)
            self.assertIn('remove and reserve',page)
            self.assertIn('400 died before the challenge',page)
            self.assertNotIn('No survival contrast was flagged',page)
            self.assertEqual(4,page.count('data-field="different"')+page.count('data-field="failed"'))

    def test_quiet_and_empty(self):
        for size in (0,1,7):
            page=render(fixture(size,quiet=True))
            self.assertIn('No survival contrast was flagged',page)
            self.assertNotIn('Which step changed survival?',page)
            self.assertNotIn('Additional interventions',page)

    def test_conditional_controls(self):
        obj=fixture(1)
        c=obj['cases'][0]
        add_relays(c)
        page=render(obj)
        parser=Tags()
        parser.feed(page)
        parser.close()
        self.assertEqual(parser.stack,[])
        panels=re.findall(r'<section class="box relay">(.*?)</section>',page,re.S)
        self.assertEqual(len(panels),3)
        a,timing,b=panels
        self.assertIn('Parent A · ID 31',a)
        self.assertIn('Parent B · ID 42',b)
        self.assertEqual(re.findall(r'<strong>(\d+)</strong>',a),['17','3','22','0'])
        self.assertEqual(re.findall(r'<strong>(\d+)</strong>',b),['9','8','4','0'])
        self.assertIn('B mated with 721 at t+1,976',timing)
        self.assertIn('child was 803',timing)
        self.assertIn('Adjacent control<small>t+1,975',timing)
        self.assertIn('52</strong></td><td>Gained survival',timing)
        self.assertIn('0</strong></td><td>Unchanged',timing)
        secondary=page.split('Additional interventions',1)[1].split('</section>',1)[0]
        self.assertIn('Parent B cannot mate · tick 124 only',secondary)
        self.assertNotIn('1,976',secondary)
        self.assertNotIn('reading',secondary)
        self.assertIn('Bar B from mating at t+1,976 only <b>0 → 18</b>',page)
        self.assertIn('Swap A’s reading at birth <b>11 → 0</b>',page)
        self.assertIn('2 of 4 repeated',page)

    def test_partial_relays(self):
        obj=fixture(1)
        c=obj['cases'][0]
        before=render(obj)
        c['relays']=dict(sensors=[],matings=[],repeat=[])
        self.assertNotIn('<div class="relays">',render(obj))
        self.assertNotIn('Untested',before)
        add_relays(c)
        del c['ends']['sham_sense_a']
        del c['repeats'][1]['ends']['refund_a']
        del c['relays']['repeat']
        partial=render(obj)
        self.assertIn('Untested',partial)
        self.assertIn('Swap A’s reading at birth <b>— → 0</b>',partial)
        del c['relays']
        self.assertIn('Other targeted tests',render(obj))
        c['relays']=dict(sensors=[dict(parent='<bad>',paid='sham',free='refund_a')])
        with self.assertRaises(ValueError): render(obj)

    def test_escape_and_validity(self):
        obj=fixture()
        unsafe='</script><img src=x onerror=alert(1)>'
        c=obj['cases'][0]
        c.update(headline=unsafe,ref=unsafe,next=unsafe,limits=[unsafe],group=unsafe)
        c['ends'][unsafe]=17
        page=render(obj)
        parser=Tags()
        parser.feed(page)
        parser.close()
        self.assertEqual(parser.stack,[])
        self.assertEqual(parser.scripts,1)
        self.assertIn('&lt;/script&gt;',page)
        self.assertIn("connect-src 'none'",page)
        self.assertIn('@media print',page)
        self.assertIn('@media(max-width:570px)',page)
        script=re.search(r'<script>(.*?)</script>',page,re.S)[1]
        digest=base64.b64encode(hashlib.sha256(script.encode('utf-8')).digest()).decode('ascii')
        self.assertIn("script-src 'sha256-"+digest+"'",page)
        self.assertEqual(page,render(obj))

    def test_broken_metadata_and_negative_counts(self):
        obj=fixture()
        obj['version']=42
        with self.assertRaises(ValueError): render(obj)
        obj=fixture()
        obj['cases'][0]['ends']['sham']=-1
        with self.assertRaises(ValueError): render(obj)

    @unittest.skipUnless(shutil.which('node'),'Node needed only for DOM interaction tests')
    def test_node_events(self):
        for size,quiet in [(0,True),(1,True),(3,False),(96,False)]:
            with self.subTest(size=size):
                obj=fixture(size,quiet=quiet)
                if size and not quiet:
                    add_relays(obj['cases'][0])
                page=render(obj)
                proc=subprocess.run(['node',str(HERE/'test_dom.js')],input=page,text=True,
                    capture_output=True,timeout=30,check=False)
                self.assertEqual(proc.returncode,0,proc.stderr)
                if size:
                    info=json.loads(proc.stdout)
                    self.assertEqual(info['cases'],size)
                    self.assertEqual(info['repeats'],0 if quiet else size-size//3)

    def test_cli_round_trip(self):
        with tempfile.TemporaryDirectory() as work:
            folder=Path(work)
            obj=fixture(historical=True)
            data=folder/'report.json'
            data.write_text(json.dumps(obj),encoding='utf-8')
            out=folder/'page.html'
            subprocess.run([sys.executable,'-B','-m','why_desk.render',str(data),'--out',str(out)],
                           cwd=HERE.parent,check=True,capture_output=True,timeout=10)
            self.assertEqual(out.read_text(encoding='utf-8'),render(obj))

if __name__=='__main__': unittest.main()
