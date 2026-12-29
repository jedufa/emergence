"""One short published pilot replay. Other checks only read or corrupt local fixtures."""
import csv
from contextlib import chdir
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from tools.assist import parser, research as a
from examples.research.duet.d4 import campaign as c


BASE = dict(schema=c.SCHEMA, cohort='pilot')
SMALL = dict(BASE, origins=[1130115396])


class D4(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.request = self.root/'request.json'
        self.request.write_bytes(a.encode(SMALL))
        self.work = self.root/'study'

    def cli(self, *args, status=0):
        proc = subprocess.run([sys.executable, '-BS', '-m', 'tools.eiel', 'assist', *map(str, args)],
                              capture_output=True, text=True, cwd=c.r.REPO, timeout=180)
        self.assertEqual(proc.returncode, status, proc.stderr)
        return json.loads(proc.stderr if status == 2 else proc.stdout)

    def test_read_only(self):
        before = set(self.root.iterdir())
        self.assertEqual(self.cli('d4', 'validate', self.request)['assignments'], 4)
        self.assertEqual(self.cli('d4', 'plan', 'b01')['schedule'][1]['geometry'], 3)
        self.assertEqual(before, set(self.root.iterdir()))
        ledger = self.root/'metrics'
        self.cli('--metrics-path', ledger, 'd4', 'plan', self.request)
        self.assertEqual(json.loads(ledger.read_text())['action'], 'd4')
        self.request.write_text('{"schema":"duet.d4.cpu.v1","cohort":"pilot","cohort":"discovery"}')
        self.cli('d4', 'run', self.request, self.work, status=2)
        self.assertFalse(self.work.exists())

    def test_explicit_path_never_launches_a_reserved_block(self):
        with chdir(self.root), patch.object(c, 'prepare', side_effect=AssertionError):
            args = parser().parse_args(['d4', 'run', 'b01', str(self.work)])
            Path('b01').write_text('invalid JSON')
            with self.assertRaisesRegex(ValueError, 'ambiguous block'):
                args.handler(args)
            Path('b01').unlink()
            Path('b01').symlink_to('absent')
            with self.assertRaisesRegex(ValueError, 'ambiguous block'):
                args.handler(args)
            explicit = parser().parse_args(['d4', 'validate', './b01'])
            with self.assertRaises(FileNotFoundError):
                explicit.handler(explicit)
            Path('b01').unlink()
            Path('b01').write_bytes(a.encode(SMALL))
            self.assertEqual(explicit.handler(explicit)['assignments'], 4)
        self.assertFalse(self.work.exists())

    def test_configuration(self):
        for cohort, count in (('pilot', 64), ('discovery', 256), ('replication', 256)):
            p = c.plan(dict(BASE, cohort=cohort))
            self.assertTrue(p['autopilot'])
            self.assertEqual(len(p['tasks']), count)
        p = c.plan(dict(SMALL, layout='rotating_scattered', rate=12, period=97))
        self.assertEqual([x['geometry'] for x in p['tasks']], [0, 0, 3, 3])
        self.assertEqual([x['period'] for x in p['tasks']], [97]*4)
        self.assertEqual([x['rate'] for x in p['tasks']], [8, 8, 12, 12])
        self.assertEqual(p['kind'], 'reused origins')
        for change in (dict(period=True), dict(arms=[]), dict(origins=[True]), dict(origins=[2**32]),
                       dict(mode='cuda'), dict(backend='cuda'), dict(period=72001), dict(seed=1),
                       dict(layout='other'), dict(rate=1), dict(layout='rotating', rate=0),
                       dict(layout='scattered', arms=['baseline']), dict(autopilot=True),
                       dict(cohort='../pilot'), dict(cohort='b01'), dict(schema='duet.d4.cpu.v9')):
            with self.subTest(change=change), self.assertRaises(ValueError):
                c.plan(dict(SMALL, **change))
        for change in (dict(period=1), dict(layout='scattered'), dict(arms=['combined'])):
            with self.assertRaises(ValueError):
                c.plan(dict(BASE, cohort='b16', **change))

    def test_challenge_risk(self):
        # The original pilot and prospective allocation identities are permanent.
        self.assertEqual(c.digest(c.plan(BASE)),
                         '35e8bd7ce8ad99bfb3ee2ff879f6a609e7e1e909e5214fb9ef6bb5125a967718')
        self.assertEqual(c.digest(c.plan(dict(BASE, cohort='b01'))),
                         '87c82c6505a5d84613a97659ab207cccfc62bc1cfe56e956422729505b9871e6')
        default = c.plan(dict(SMALL, challenge_risk=384))
        self.assertEqual(default['tasks'], c.plan(SMALL)['tasks'])
        self.assertEqual(default['kind'], 'reference')
        for cohort in c.REFERENCE:
            p = c.plan(dict(BASE, cohort=cohort, challenge_risk=0))
            self.assertEqual(p['kind'], 'reused origins')
            self.assertTrue(all(x['challenge_risk'] == 0 for x in p['tasks']))
        for risk in (-1, 1025, True, 384.0, '384', None):
            with self.subTest(risk=risk), self.assertRaisesRegex(ValueError, 'challenge_risk'):
                c.plan(dict(BASE, challenge_risk=risk))
        for risk in (384, 1024):
            with self.assertRaisesRegex(ValueError, 'fixed challenge'):
                c.plan(dict(BASE, cohort='b01', challenge_risk=risk))
        self.request.write_bytes(a.encode(dict(SMALL, layout='rotating_scattered', challenge_risk=1024)))
        p = self.cli('d4', 'plan', self.request)
        self.assertEqual(p['risk_per_1024'], [144, 1024])
        self.assertEqual([x['geometry'] for x in p['schedule']], [0, 0, 3, 3])
        self.assertTrue(all(x['challenge_risk'] == 1024 for x in p['schedule']))

    def test_development_risk(self):
        baseline = c.plan(SMALL)
        for value in (144, [144]*24):
            p = c.plan(dict(SMALL, development_risk=value))
            self.assertEqual(p['kind'], 'reference')
            self.assertEqual(p['tasks'], baseline['tasks'])
        for value in (True, '144', 3.0, -1, 1025, None, [], [144]*23, [144]*25,
                      [144]*23+[True], [1025]+[1]*23, [10]*23+[None]):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'development_risk'):
                c.plan(dict(SMALL, development_risk=value))
        for cohort in c.REFERENCE:
            p = c.plan(dict(BASE, cohort=cohort, development_risk=0))
            self.assertEqual(p['kind'], 'reused origins')
            self.assertTrue(all(x['development_risk'] == [0]*24 for x in p['tasks']))
        for cohort in c.BLOCKS:
            with self.assertRaisesRegex(ValueError, 'fixed development'):
                c.plan(dict(BASE, cohort=cohort, development_risk=144))
        values = [0, 144, 1024]*8
        self.request.write_bytes(a.encode(dict(SMALL, layout='rotating_scattered', rate=12,
                                               period=101, development_risk=values, challenge_risk=12)))
        p = self.cli('d4', 'plan', self.request)
        self.assertEqual(p['risk_per_1024'], [values, 12])
        self.assertTrue(all(x['development_risk'] == values for x in p['schedule']))
        self.assertEqual(p['phase_ticks'], [57600, 14400])

    def test_named_blocks_and_exclusions(self):
        used = set()
        for i in range(1, 17):
            p = c.plan(dict(BASE, cohort=f'b{i:02}'))
            self.assertEqual((p['kind'], len(p['tasks']), p['autopilot']), ('expansion', 256, False))
            for left, right in zip(p['tasks'][::2], p['tasks'][1::2]):
                self.assertEqual((left['arm'], right['arm']), ('combined', 'rotating_scattered'))
                self.assertEqual((left['geometry'], right['geometry']), (0, 3))
                self.assertEqual(left, dict(right, arm='combined', geometry=0))
                self.assertEqual((left['native'], left['rate'], left['period']), ('combined', 8, 0))
                used.update((left['seed'], left['field']))
        self.assertEqual(len(used), 4096)
        path = self.root/'ledger'
        for raw in ('', '-1', '4294967296', '1e2', '1130115396', '1315025732'):
            path.write_text(raw)
            self.cli('d4', 'validate', self.request, '--reserved', path, status=2)
        path.write_text('1001\n')
        self.assertTrue(self.cli('d4', 'validate', self.request, '--reserved', path)['ok'])
        with self.assertRaisesRegex(ValueError, 'original --reserved'):
            c.check_ledger(path, None)

    def test_offline_expansion_evidence(self):
        report=self.cli('d4','evidence')
        self.assertEqual(report['worlds'],report['blocks']*256)
        self.assertEqual(report['origins'],report['rotating_minus_static']['assigned'])
        self.assertNotIn('detail',report)
        self.assertIn('1169510073',report['interventions']['narrow']['strict_hits'])
        self.assertFalse(self.work.exists())

    def test_followup_evidence(self):
        feedback=self.cli('d4','evidence','--study','feedback')
        self.assertEqual(feedback['entrants'],161)
        self.assertEqual(feedback['direct_births']['384']['total'],22)
        pressure=self.cli('d4','evidence','--study','pressure')
        self.assertEqual(pressure['risk_per_1024'],288)
        self.assertEqual(pressure['panels']['check']['intact'],41)
        self.assertEqual(pressure['permuted_minus_ordered']['wins'],5)
        self.assertNotIn('detail',pressure)
        self.assertFalse(self.work.exists())

    def test_pair_review_on_real_results_and_audit(self):
        from examples.research.duet.d4.expansion import archive
        raw=dict(BASE,cohort='b01')
        p=c.plan(dict(raw,autopilot=True))
        self.assertTrue(p['autopilot'])
        self.assertEqual(p['tasks'],c.plan(raw)['tasks'])
        staged=self.root/'reservation'
        staged.mkdir()
        for name,data in a.artifacts(p['reservation']).items():
            (staged/name).write_bytes(data)
        archive.unpack(c.r.HERE/'data/expansion/g1/worlds', self.root, 'g1','worlds')
        with (self.root/'b01/results.csv').open() as stream:
            rows=[{k:v if k=='arm' or k.endswith('_sha256') else int(v)
                   for k,v in x.items()} for x in csv.DictReader(stream)]
        expected=c.reference(p)
        self.assertEqual(len(expected),len(rows))
        for row in rows:
            self.assertEqual(expected[row['seed'],row['arm']],{k:str(v) for k,v in row.items()})
        model=dict(plan=c.digest(p))
        out=self.root/'join'
        out.mkdir()
        receipt=c.finish(self.root,p,model,rows,out,True)
        known=a.load(self.root/'b01/paired.json')
        self.assertEqual(known,a.load(out/'review.json'))
        self.assertEqual(receipt['followup'],known['followup'])
        self.assertEqual(receipt,c.finish(self.root,p,model,rows,out,False))
        (out/'review.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'join drift'):
            c.finish(self.root,p,model,rows,out,False)

    def test_external_registry_plan_only(self):
        registry = self.root/'registry'
        registry.mkdir()
        (registry/'.lock').touch()

        def fixture(name, seed, field, arms=('combined', 'hidden')):
            spec = dict(name=name, backend='cpu', first=seed, field_first=field, stride=2, founders=2,
                        arms=list(arms), contrasts=[['combined','hidden']])
            dest = registry/name
            dest.mkdir()
            for fn, raw in a.artifacts(spec).items():
                (dest/fn).write_bytes(raw)
            return dict(schema=c.SCHEMA, experiment=name)

        request = fixture('example', 1700100031, 1800100031)
        with patch.object(a, 'check_public') as check:
            self.assertEqual(c.plan(request, registry)['kind'], 'registered experiment')
            check.assert_called_once_with({1700100031,1700100033,1800100031,1800100033})
            all_four = fixture('full', 1700100051, 1800100051, c.r.ARMS)
            p = c.plan(dict(all_four, layout='rotating', period=30, rate=9), registry)
            self.assertTrue(p['autopilot'])
            self.assertIsNone(c.reference(p))
            self.assertEqual([x['geometry'] for x in p['tasks']], [0, 0, 2, 2]*2)
            with self.assertRaisesRegex(ValueError, 'complete reservation'):
                c.plan(dict(all_four, origins=[1700100051]), registry)
            special = fixture('special', 1700100071, 1800100071, ('combined', 'hidden', 'rotating_scattered'))
            with self.assertRaisesRegex(ValueError, 'fixed challenge'):
                c.plan(dict(special, challenge_risk=0), registry)
            with self.assertRaisesRegex(ValueError, 'fixed development'):
                c.plan(dict(special, development_risk=[0]*24), registry)
        self.assertEqual(c.plan(BASE)['kind'], 'reference')
        with self.assertRaises(ValueError):
            c.plan(request)
        ledger = self.root/'excluded'
        ledger.write_text('1800100031\n')
        with self.assertRaisesRegex(ValueError, 'external reservation'):
            c.plan(request, registry, ledger)
        for name, seed, field in (('pilotcopy', 1130100413, 100), ('fieldcopy', 200, 1335010511),
                                  ('blockcopy', 1160100749, 300)):
            with self.assertRaisesRegex(ValueError, 'reserved D4'):
                c.plan(fixture(name, seed, field), registry)
        fixture('overlap', 1700100033, 400)
        with self.assertRaisesRegex(ValueError, 'reserved by'):
            c.plan(request, registry)
        ledger.write_text('1315010749\n')
        with self.assertRaisesRegex(ValueError, 'external reservation'):
            c.plan(BASE, reserved=ledger)

    def test_highest_checkpoint_across_interruptions(self):
        dirs = [self.root/str(i) for i in range(4)]
        for d in dirs:
            (d/'native').mkdir(parents=True)
        for i in (0, 1, 2):
            (dirs[i]/'native/state1.sealed').touch()
        for i in (0, 1):
            (dirs[i]/'native/state3.sealed').touch()
        with patch.object(c.r, 'restore'):
            self.assertEqual(c.recoverable(dirs, 1, ()), (3, dirs[1]/'native'))
        with self.assertRaises(ValueError):
            c.recoverable(dirs, 1, (bytes(32),bytes(32)))
        (dirs[3]/'native/state3.sealed').symlink_to(dirs[0]/'native/state3.sealed')
        with patch.object(c.r, 'restore'), self.assertRaisesRegex(ValueError, 'symlinked'):
            c.recoverable(dirs, 1, ())

    def test_published_physical_rows(self):
        names = {'seed', 'field', 'arm', *c.paired.COUNTS, *c.paired.FRAMES}
        for cohort, count in (('pilot', 64), ('discovery', 256), ('replication', 256)):
            rows = c.reference(c.plan(dict(BASE, cohort=cohort)))
            self.assertEqual(len(rows), count)
            for row in rows.values():
                self.assertEqual(set(row), names)
                c.paired.physical(row)

    def test_bad_nonreference_rows_rejected_at_execution_and_audit(self):
        p = c.plan(SMALL)
        task = p['tasks'][0]
        source = c.reference(p)[task['seed'], task['arm']]
        original = {k: v if k == 'arm' or k.endswith('_sha256') else int(v) for k,v in source.items()}
        for i, (change, error) in enumerate((
                (dict(returns=9999999), 'harvest or movement'),
                (dict(earned=-1), 'population or phase'),
                (dict(unexpected=1), 'native report'),
                (dict(paid=None), 'native report'))):
            with self.subTest(change=change):
                root = self.root/str(i)
                (root/'attempts').mkdir(parents=True)
                (root/'cases').mkdir()
                row = {k: v for k,v in dict(original, **change).items() if v is not None}

                def simulated(exe, dest, *args, **kwargs):
                    dest.mkdir()
                    (dest/'output').write_text(''.join(f'{k} {v}\n' for k,v in row.items()
                                                       if type(v) is int and k not in ('seed','field')))
                    return row

                with patch.object(c.r, 'identity'), patch.object(c.r, 'simulate', simulated):
                    with self.assertRaisesRegex(ValueError, error):
                        c.execute(root, None, {}, (0, task), None)
                case = root/'cases/000000'
                self.assertFalse(case.exists())
                # Even a matching report hash and receipt cannot attest impossible physics.
                (root/'attempts/000000/000000').rename(case)
                receipt = dict(index=0, task=task, model=c.digest({}), row=row,
                               output=c.r.digest(case/'native/output'))
                c.r.emit(case/'receipt.json', dict(data=receipt, sha256=c.digest(receipt)))
                with self.assertRaisesRegex(ValueError, error):
                    c.read_case(root, {}, (0, task), None)

    def test_build_pins_pristine_and_transformed_sources(self):
        plan = c.plan(SMALL)
        repo = self.root/'checkout'
        repo.mkdir()
        adapter = repo/'adapter.py'

        def build(folder, mode):
            tree = folder/(mode+'-source')
            tree.mkdir(parents=True)
            exe = folder/mode
            exe.write_bytes(b'fixture')
            (tree/'world.cpp').write_bytes((repo/'world.cpp').read_bytes())
            (tree/'kernel.cu').write_bytes((repo/'kernel.cu').read_bytes()+b'patched')
            exe.with_suffix('.sources').write_text(''.join(
                f'{c.r.digest(tree/k)}  {k}\n' for k in ('kernel.cu', 'world.cpp')))
            if change == 'disposable':
                (tree/'kernel.cu').write_bytes(b'damaged after compilation')
            elif change == 'replace':
                temp = repo/'replacement'
                temp.write_bytes(adapter.read_bytes())
                temp.replace(adapter)
            else:
                (repo/change).write_bytes(b'edited during compilation')
            return exe

        with patch.object(c.r, 'HERE', repo), patch.object(c.r, 'REPO', repo), \
                patch.object(c, 'adapters', lambda: [adapter]), patch.object(c.r, 'build', build):
            for change in ('world.cpp', 'kernel.cu', 'adapter.py', 'replace', 'disposable', 'unrelated.csv'):
                with self.subTest(change=change):
                    (repo/'world.cpp').write_text('#include "kernel.cu"\n')
                    (repo/'kernel.cu').write_bytes(b'original')
                    adapter.write_bytes(b'adapter')
                    if change == 'unrelated.csv':
                        c.prepare(self.work, plan, None, None)
                        _, model = c.check_model(self.work, plan)
                        self.assertEqual(model['inputs']['kernel.cu'], a.digest(b'original'))
                    else:
                        reason = 'dependency drift' if change == 'disposable' else 'changed during build'
                        with self.assertRaisesRegex(ValueError, reason):
                            c.prepare(self.work, plan, None, None)
                        self.assertFalse(self.work.exists())

    def test_dynamic_admission(self):
        pause = self.root/'STOP'
        first = threading.Event()
        third = threading.Event()
        items = list(enumerate('abcd'))

        def uneven(item):
            i, value = item
            if i == 0:
                first.set()
                self.assertTrue(third.wait(5), 'slow world blocked the next dispatch')
            elif i == 1:
                self.assertTrue(first.wait(5))
            elif i == 2:
                pause.touch()
                third.set()
            else:
                self.fail('admitted another assignment after stop')
            return value

        self.assertEqual(c.schedule(items, 2, pause, uneven), dict(items[:3]))
        self.assertEqual(c.schedule(items, 2, pause, uneven), {})
        pause.unlink()
        seen = []

        def fail(item):
            seen.append(item)
            raise ValueError('worker failure')

        with self.assertRaisesRegex(ValueError, 'worker failure'):
            c.schedule(items, 2, pause, fail)
        self.assertTrue(1 <= len(seen) <= 2)

    def test_pilot_pause_recover_and_audit(self):
        path, moved = self.root/'ledger', self.root/'moved'
        path.write_bytes(b'1001\n')
        x = self.cli('d4', 'run', self.request, self.work, '--limit', 2, '--reserved', path)
        self.assertEqual((x['complete'], x['joined']), (2, False))
        self.assertEqual(a.load(self.work/'model.json')['reserved'], a.digest(path.read_bytes()))
        inputs = a.load(self.work/'model.json')['inputs']
        for key in ('examples/research/duet/d4/paired.py', 'examples/research/duet/d4/expansion/check.py',
                    'tools/assist/research.py'):
            self.assertEqual(inputs[key], c.r.digest(c.r.REPO/key))
        path.rename(moved)
        self.cli('d4', 'resume', self.work, status=2)
        for raw in (b'1130115396\n', b'1002\n', b'1001\r\n'):
            path.write_bytes(raw)
            error = self.cli('d4', 'resume', self.work, '--reserved', path, status=2)
            self.assertIn('original --reserved', error['detail'])
        self.assertEqual(self.cli('d4', 'status', self.work)['complete'], 2)
        self.assertFalse((self.work/'attempts/000002').exists())
        self.cli('d4', 'run', self.request, self.work, status=2)
        self.assertTrue(self.cli('d4', 'stop', self.work)['stop_requested'])
        self.assertFalse(self.cli('d4', 'audit', self.work, status=1)['ok'])
        with c.lock(self.work, True):
            self.cli('d4', 'resume', self.work, status=2)
            self.assertEqual(self.cli('d4', 'status', self.work)['complete'], 2)
        # The next attempt crashed before any sealed save was available.
        interrupted = self.work/'attempts/000002/000000/native'
        interrupted.mkdir(parents=True)
        (interrupted/'state1').write_bytes(b'unfinished')
        final = self.cli('d4', 'resume', self.work, '--jobs', 2, '--reserved', moved)
        self.assertTrue(interrupted.is_dir())
        self.assertEqual(final['receipt']['ticks'], 1817)
        self.assertEqual(final['receipt']['decisions'], 67719)
        self.assertEqual(self.cli('d4', 'resume', self.work)['started'], 0)
        self.assertEqual(self.cli('d4', 'audit', self.work)['receipt'], final['receipt'])
        # This origin dies before entry. Only its checkpoint configuration can change.
        task = c.plan(dict(SMALL, challenge_risk=0))['tasks'][3]
        native = self.root/'custom'
        row = c.r.simulate(self.work/'main', native, task['seed'], task['native'], task['field'],
                           challenge_risk=0)
        model = a.load(self.work/'model.json')
        c.check_native(native, task, row, model, None)
        raw = (native/'state4').read_bytes()
        self.assertEqual(struct.unpack_from('<9I', raw),
                         (0xd4000001, 3, task['field'], 1, 1, 0, 0, 8, 0))
        self.assertEqual(raw[36:], (self.work/'cases/000003/native/state4').read_bytes()[24:])
        with self.assertRaisesRegex(ValueError, 'checkpoint configuration'):
            c.check_native(native, dict(task, challenge_risk=1), row, model, None)

        # A future change is bound even if the founder never gets that far.
        values = [144]*23+[1024]
        later = self.root/'later'
        schedule = dict(task, development_risk=values)
        row = c.r.simulate(self.work/'main', later, task['seed'], task['native'], task['field'],
                           challenge_risk=0, development_risk=values)
        c.check_native(later, schedule, row, model, None)
        v4 = (later/'state4').read_bytes()
        self.assertEqual(struct.unpack_from('<33I', v4),
                         (0xd4000001, 4, task['field'], 1, 1, 0, 0, 8, 0, *values))
        self.assertEqual(v4[132:], raw[36:])
        with self.assertRaisesRegex(ValueError, 'checkpoint configuration'):
            c.check_native(later, dict(schedule, development_risk=[144]*23+[1]), row, model, None)
        peer = self.cli('tracks', '--cpu', self.work)['tracks']['cpu'][0]
        self.assertEqual((peer['adapter'], peer['native']['joined'], peer['progress']['completed']),
                         ('d4', True, 4))
        with (self.work/'join/results.csv').open() as f:
            self.assertEqual([x['arm'] for x in csv.DictReader(f)], list(c.r.ARMS))
        for name in ('main', 'main.sources', 'join/results.csv', 'plan.json', 'cases/000000/native/state4'):
            path = self.work/name
            original = path.read_bytes()
            path.write_bytes(original+b'X')
            with self.subTest(file=name):
                self.cli('d4', 'resume', self.work, status=2)
            path.write_bytes(original)

        # A completed panel can lose the driver before the final join.
        # An edit after admission must not be hidden by its in-memory copy.
        (self.work/'join').rename(self.root/'previous-join')
        args = parser().parse_args(['d4', 'resume', str(self.work)])
        read = c.read_case
        for name in ('model.json', 'plan.json'):
            path = self.work/name
            original = path.read_bytes()

            def edit_after_read(*pargs):
                row = read(*pargs)
                path.write_bytes(a.encode(dict(json.loads(original), altered=True)))
                return row

            with self.subTest(file=name), patch.object(c, 'read_case', edit_after_read):
                with self.assertRaisesRegex(ValueError, 'identity'):
                    args.handler(args)
                self.assertFalse((self.work/'join').exists())
            path.write_bytes(original)
        self.assertEqual(args.handler(args)['receipt'], final['receipt'])
