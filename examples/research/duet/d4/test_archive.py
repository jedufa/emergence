"""Lossless block restoration and independent structural checks."""
from pathlib import Path
import shutil
import tempfile
import unittest

from . import audit, gradient, run as r
from .expansion import archive, causal, ledger


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root=Path(cls.temp.name)
        cls.path=r.HERE/'data/expansion'
        cls.report=archive.materialize(cls.path,cls.root)

    def test_completed_expansion_receipt(self):
        from . import campaign
        from .expansion import completion
        doc=r.assist.load(self.path/'completion.json')
        result=completion.verify(self.root,doc['blocks'],campaign.BLOCKS)
        self.assertEqual(result,doc['summary'])
        self.assertEqual(result['counts']['founders'],2048)
        self.assertEqual(set(result['survivors']),{'1169510073','1175623137','1189257667','1189946885'})

    def test_population_and_diagnostics(self):
        report=self.report
        self.assertEqual(report['origins'],128*len(report['blocks']))
        self.assertEqual(report['blocks'],list(archive.campaign.BLOCKS[:len(report['blocks'])]))
        self.assertEqual(report['worlds'],2*report['origins'])
        self.assertEqual(report['readings']['entrants'],85)
        self.assertEqual(report['readings']['entry']['totals']['eligible'],7044)
        section=report.get('mechanisms',report.get('interim_mechanisms'))
        for x in section.values():
            self.assertEqual(x['control']['copies'],2*x['carriers'])
            self.assertLessEqual(x['control']['changed'],x['control']['available'])
            self.assertLessEqual(len(x['hits']),x['carriers'])
        data=archive.describe_blocks(self.root,archive.GROUPS['g1'],True)
        self.assertEqual(data['mechanisms']['narrow']['hits'],[])
        self.assertEqual(data['mechanisms']['wide']['hits'],[])
        self.assertEqual(data['contrast']['losses'],177)
        self.assertEqual(data['contrast']['wins'],0)

    def test_direct_births(self):
        from . import focal
        folder=self.path.parent/'focal'
        data=focal.check(self.root,folder)
        self.assertEqual(data,r.assist.load(folder/'audit.json'))
        self.assertEqual(data['384']['silent_row']['more_births'],6)
        self.assertEqual(data['384']['silent_row']['intact_minus_births'],159)
        self.assertEqual(data['144']['silent_row']['fewer_births'],2)
        self.assertEqual(data['384']['unrelated']['changed'],26)

    def test_focal_latest_exposure(self):
        from . import parents
        from struct import pack
        picks=[(j,j+100,int(j>0)) for j in range(16)]
        frame=bytes(26816)+pack('<512H',*([509]*512))
        rows=[[risk,m,j,u,509,3,1,0,2,6,0,m*w*3,0,-1] for risk in parents.RISKS
              for m in (0,1) for j,u,w in picks]
        def parse():
            raw=''.join(' '.join(map(str,row))+'\n' for row in rows)
            return parents.parse(raw,'b09',dict(seed='1'),frame,picks)
        self.assertEqual(parse()[1]['exposed'],15)
        rows[16][-2]=1
        with self.assertRaisesRegex(ValueError,'lifetime exposure'):
            parse()
        rows[16][-2]=0
        rows[17][6]=2
        with self.assertRaisesRegex(ValueError,'decision divergence'):
            parse()

    def test_extra_outputs_and_corrected_partition(self):
        from . import minority
        folder=self.path.parent/'minority'
        data=minority.check(self.root,folder)
        self.assertEqual(data,r.assist.load(folder/'audit.json'))
        self.assertEqual(data['known']['wide']['alive'],[])
        self.assertEqual(len(data['other']['wide']['rescue']),4)
        self.assertEqual(len(data['other']['wide']['loss']),1)
        old=folder/'invalid'
        rec=r.assist.load(old/'receipt.json')
        for f,key in (('copies.csv','primary'),('replay.csv','alternate')):
            self.assertEqual(rec[key],r.digest(old/f))
            earlier=audit.rows(old/f)
            later=audit.rows(folder/f)
            for x,y in zip(earlier,later,strict=True):
                if y['trial']=='gather_rest':
                    self.assertEqual(x['altered'],'0')
                    self.assertGreater(int(y['altered']),0)
                    self.assertGreaterEqual(int(y['first']),0)
                else:
                    self.assertEqual(x,y)

    def test_late_panel_births_and_isolation(self):
        from . import exposure, parents, second_panel
        base=self.path.parent
        extra=second_panel.verify(self.root,base/'second_panel')
        self.assertEqual(extra,r.assist.load(base/'second_panel/audit.json'))
        self.assertEqual((extra['entrants'],extra['trials'],extra['decisions']),(161,206080,23009190))
        self.assertEqual(len(extra['all_four']),22)
        result=parents.verify(self.root,base/'parents',base/'second_panel')
        self.assertEqual(result,r.assist.load(base/'parents/audit.json'))
        split=exposure.summarize(self.root,base)
        self.assertEqual(split,r.assist.load(base/'parents/by_status.json'))
        self.assertEqual(split['all']['high'],result['contrasts']['384']['total'])
        self.assertEqual(split['all']['energy'],extra['contrasts']['living']['grouped']['total'])
        self.assertEqual(split['lost']['high'],0)
        self.assertEqual(split['lost_narrow']['high'],14)

    def test_last_block_direct_births(self):
        from . import held_focal
        folder=self.path.parent/'held_focal'
        data=held_focal.check(self.root,folder)
        self.assertEqual(data,r.assist.load(folder/'audit.json'))
        self.assertEqual(data['384']['silent_row']['more'],4)
        self.assertEqual(data['384']['row_without_gain']['more'],4)
        self.assertEqual(data['384']['silent_row']['intact_minus_births'],54)
        self.assertEqual(data['144']['silent_row']['intact_minus_births'],-8)

    def test_matched_schedule_transfers(self):
        from . import predictability as p
        folder=self.path.parent/'predictability'
        data=p.check(self.root,folder)
        self.assertEqual(data,r.assist.load(folder/'audit.json'))
        self.assertEqual(data['trials'],25600)
        self.assertEqual(data['decisions'],3033765)
        self.assertTrue(all(data['sources'][s]['prediction'] for s in data['selected']))
        self.assertEqual(data['other_pass'],5)
        for example in (dict(field=1),dict(field=1351603191)):
            for m in (0,1):
                a,b=p.fields(example,m)
                self.assertEqual(a[0],b[0])
                self.assertGreater(a[1],b[1])
                for site in (0,127,900,1023):
                    self.assertEqual(sum(v[site] for v in a[2]),sum(v[site] for v in b[2]))

    def test_repack_and_detect_section_drift(self):
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)/'worlds'
            archive.package(self.root,folder,'g1','worlds')
            for path in folder.iterdir():
                self.assertEqual(path.read_bytes(), (self.path/'g1/worlds'/path.name).read_bytes())
            with (folder/'results.csv').open('ab') as stream:
                stream.write(b'extra\n')
            with self.assertRaisesRegex(ValueError,'extra rows'):
                archive.unpack(folder,Path(name)/'copy','g1','worlds')

    def test_explicit_replay_autopilot_receipt(self):
        from . import campaign
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)/'b01'
            shutil.copytree(self.root/'b01',folder)
            request=dict(schema=campaign.SCHEMA,cohort='b01',autopilot=True,mode='alt')
            r.emit(folder/'replay-request.json',request)
            model=r.assist.load(folder/'model.json')
            receipt=r.assist.load(folder/'receipt.json')
            review=r.assist.load(folder/'paired.json')
            model['plan']=campaign.digest(campaign.plan(request))
            receipt.update(plan=model['plan'],model=campaign.digest(model),
                           review_sha256=campaign.digest(review),followup=review['followup'])
            def replace(file,value):
                (folder/file).unlink()
                r.emit(folder/file,value)
            replace('model.json',model)
            replace('receipt.json',receipt)
            ledger.check(folder,'b01')
            with self.assertRaisesRegex(ValueError,'only the original plans'):
                archive.package(folder.parent,folder.parent/'dst','g1','worlds')
            receipt['review_sha256']='0'*64
            replace('receipt.json',receipt)
            with self.assertRaisesRegex(ValueError,'paired join'):
                ledger.check(folder,'b01')

    def test_reject_changed_contrast(self):
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)/'b01'
            shutil.copytree(self.root/'b01',folder)
            receipt=r.assist.load(folder/'receipt.json')
            receipt['contrasts'][0]['difference_pp']*=-1
            (folder/'receipt.json').unlink()
            r.emit(folder/'receipt.json',receipt)
            with self.assertRaisesRegex(ValueError,'block paired contrast'):
                ledger.check(folder,'b01')

    def test_intervention_matches_independent_entry_counts(self):
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)
            b=next(k for k in archive.GROUPS['g1'] if (self.root/k/'wide/census.csv').is_file())
            shutil.copytree(self.root/b,folder/b)
            path=folder/b/'wide'
            rows=audit.rows(path/'census.csv')
            rows[0]['row5']=int(rows[0]['row5'])+1
            (path/'census.csv').unlink()
            r.table(path/'census.csv',rows)
            receipt=r.assist.load(path/'receipt.json')
            receipt['census.csv']=r.digest(path/'census.csv')
            (path/'receipt.json').unlink()
            r.emit(path/'receipt.json',receipt)
            with self.assertRaisesRegex(ValueError,'population census disagree'):
                causal.verify(folder,b,'wide',path)

    def test_calibrated_difficulty(self):
        path=self.path.parent/'gradient'
        prior=None
        for panel,count in (('calibration',40),('check',41)):
            x=gradient.check(self.root,path/panel,panel,prior)
            self.assertEqual(x,r.assist.load(path/panel/'audit.json'))
            self.assertEqual((x['selected'],x['assigned'],x['entrants']),(288,512,85))
            self.assertEqual(x['levels']['288']['intact']['alive'],count)
            prior=x
        paired=prior['levels']['288']['intact_minus_latest']
        self.assertEqual((paired['wins'],paired['losses'],paired['ties']),(3,9,500))

    def test_choose_pressure_without_controller_results(self):
        counts=dict(zip(gradient.LEVELS,[12,10,7,5,4,0],strict=True))
        self.assertEqual(gradient.choose(counts,12),240)
        self.assertEqual(gradient.grid('check',dict(selected=384)),(384,))
        self.assertEqual(gradient.grid('check',dict(selected=240)),(240,384))
        with self.assertRaises(ValueError):
            gradient.choose(counts,11)
        x=next(x for x in audit.rows(self.root/'b01/results.csv') if x['entry_active']=='0')
        y=gradient.one(None,None,dict(block='b01',**x),(144,))[0]
        with self.assertRaisesRegex(ValueError,'no entry'):
            gradient.validate(dict(block='b01',**x),dict(y,active=1),144,'intact')
