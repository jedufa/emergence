"""Check the self-contained HTML and the exact records it exports. No live jobs."""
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

from desk import contract as C
from desk.render import HERE, render


def sample(with_case=True):
    cases=[]
    if with_case:
        injection='</script><img src=x onerror=alert(1)>'
        cases.append(dict(id='sample-1',category='Evidence',title='Is there an exception?',
            context=injection,selection='Illustrative checks',lead='Review condition',observed='A',
            counter='B',verdict=injection,rivals=['First','Second'],
            proposal=dict(operation='event',question='Try an alternative?',arms=['Reference','Comparison'],
                groups=2,scope='matched origins',upper_ticks_per_arm=14400,
                change='Recover the difference',stop='Fail on a missing arm'),
            chart=dict(type='facts',measure='Recorded differences',
                       rows=[dict(label='Observed & checked',value=injection)],
                       hint='Test only'),sources=[dict(path='fixture.json',sha256='f'*64)]))
    book=dict(version='emergence.casebook/1',title='Example',cases=cases,cohorts=[])
    return dict(revision=C.digest(book),book=book)


class Inspector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids=set()
        self.scripts=0

    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a:
            if a['id'] in self.ids:
                raise ValueError('duplicated id')
            self.ids.add(a['id'])
        if tag=='script':
            self.scripts+=1
        if tag in ('form','img','iframe','object','link','embed') or 'src' in a or any(k.startswith('on') for k in a):
            raise ValueError('unexpected element or source')


class TestReader(unittest.TestCase):
    def test_self_contained_and_inert(self):
        for obj in [sample(),sample(False),C.load()]:
            with self.subTest(count=len(obj['book']['cases'])):
                page=render(obj)
                parser=Inspector()
                parser.feed(page)
                parser.close()
                self.assertEqual(parser.scripts,2)
                self.assertNotIn('@@',page)
                self.assertIn("connect-src 'none'",page)
                self.assertIn('width=device-width',page)
                self.assertIn('@media(max-width:590px)',page)
                script=re.search(r'<script>(.*?)</script>',page,re.S)[1]
                digest=base64.b64encode(hashlib.sha256(script.encode('utf-8')).digest()).decode('ascii')
                self.assertIn("script-src 'sha256-"+digest+"'",page)
                payload=re.search(r'type="application/json">(.*?)</script>',page,re.S)[1]
                self.assertEqual(json.loads(payload)['snapshot'],obj)
                self.assertNotIn('<',payload)

    def test_reject_stale_malformed_or_ambiguous_snapshot(self):
        for malformed in ('stale','schema','id','duplicate'):
            with self.subTest(kind=malformed):
                obj=sample()
                if malformed=='stale': obj['revision']='a'*64
                if malformed=='id': obj['book']['cases'][0]['id']='../../target'
                if malformed=='schema': obj['book']['version']='untested'
                if malformed=='duplicate': obj['book']['cases']*=2
                if malformed!='stale': obj['revision']=C.digest(obj['book'])
                with self.assertRaises(ValueError):
                    render(obj)

    @unittest.skipUnless(shutil.which('node'),'Node needed only for offline UI interaction tests')
    def test_events_and_export_contract(self):
        for obj in [sample(),sample(False),C.load()]:
            with self.subTest(count=len(obj['book']['cases'])):
                p=subprocess.run(['node',str(HERE/'dom_test.js')],input=render(obj),text=True,
                    capture_output=True,timeout=20,check=False)
                self.assertEqual(p.returncode,0,p.stderr)
                drafts=json.loads(p.stdout)
                self.assertEqual(len(drafts),4*len(obj['book']['cases']))
                for d in drafts:
                    result=C.estimate(obj,d)
                    self.assertFalse(result['scheduled'])
                    self.assertEqual(result['action'],d['action'])
                    self.assertEqual(result['groups'],2 if d['action']=='propose' else 0)

    @unittest.skipUnless(shutil.which('node'),'Node needed only for offline UI interaction tests')
    def test_check_page_command(self):
        from desk.check_page import check
        obj=sample()
        obj['book']['cases'].append(dict(obj['book']['cases'][0],id='sample-2'))
        obj['book']['cohorts']=[dict(cohort='Batch 42',attention=dict(
            budgets=dict(hash=[1,3]),indicators=dict(structural=[2,2])),starts=5,survived=2)]
        obj['revision']=C.digest(obj['book'])
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            page=root/'Investigator.html'
            for record in (obj,sample(False),C.load()):
                with self.subTest(count=len(record['book']['cases'])):
                    (root/'book.json').write_text(json.dumps(record,sort_keys=True),encoding='utf-8')
                    page.write_bytes(render(record).encode())
                    before={p.name:p.read_bytes() for p in root.iterdir()}
                    proc=subprocess.run([sys.executable,'-B','-m','desk.check_page',folder],
                        cwd=HERE.parent,text=True,capture_output=True,timeout=30,check=False)
                    self.assertEqual(proc.returncode,0,proc.stderr)
                    verified=json.loads(proc.stdout)
                    self.assertFalse(verified['scheduled'])
                    self.assertEqual(verified['verified_drafts'],4*len(record['book']['cases']))
                    self.assertEqual(verified['revision'],record['revision'])
                    self.assertEqual(before,{p.name:p.read_bytes() for p in root.iterdir()})
                    page.write_bytes(page.read_bytes()+b' ')
                    with self.assertRaisesRegex(ValueError,'differs'):
                        check(root)
                    other=sample(not record['book']['cases'])
                    page.write_bytes(render(other).encode())
                    with self.assertRaisesRegex(ValueError,'snapshot differs'):
                        check(root)

    def test_file_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            here=Path(folder)
            obj=sample()
            p=here/'snapshot.json'
            p.write_text(json.dumps(obj),encoding='utf-8')
            out=here/'reader.html'
            subprocess.run([sys.executable,'-B','-m','desk.render','--book',str(p),'--out',str(out)],
                           cwd=HERE.parent,check=True,capture_output=True,timeout=10)
            self.assertEqual(out.read_text(encoding='utf-8'),render(obj))

if __name__=='__main__': unittest.main()
