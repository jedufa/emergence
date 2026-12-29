"""Audit the recorded CPU comparisons without launching evolutionary simulations."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
NAMESPACE = 'examples.research.duet.experience.'
T = 'headroom/from_birth/transfer/'
D = 'duplication/'
A = D+'access/'
C = A+'decisions/'
L = 'linkage/'
N = 'natural_ties/'
BASE = '225d569b44def42ba4bca37244c06cf43184a5cb'
READER = '05e589857b147179267f02a226cdab484a8eea06e0b275abbf89e4dd23fecaf7'


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def protocols(history=False):
    with (HERE/'MEMORY_PROTOCOLS.csv').open() as f:
        rows = list(csv.DictReader(f))
    seen = set()
    for r in rows:
        path = r['record']
        commit = r['public_commit']
        require(path not in seen and re.fullmatch(r'[a-zA-Z0-9_./]+',path) and
                Path(path).is_relative_to('.') and '..' not in Path(path).parts and
                re.fullmatch('[a-f0-9]{40}',commit),'protocol identity')
        seen.add(path)
        blob = (HERE/path).read_bytes()
        require(len(blob)==int(r['bytes']) and sha256(blob).hexdigest()==r['sha256'],path)
        if history:
            def git(*args):
                return subprocess.check_output(['git',*args],cwd=ROOT)
            name = (HERE/path).relative_to(ROOT).as_posix()
            created = git('log','--reverse','--format=%H','--diff-filter=A',BASE+'..HEAD',
                          '--',name).decode().splitlines()
            require(created==[commit] and git('show',commit+':'+name)==blob,'revision '+path)
    expected = {p.relative_to(HERE).as_posix() for family in (D,N,T,L)
                for p in (HERE/family).rglob('*PLAN.md')}
    expected.update(p.relative_to(HERE).as_posix() for p in (HERE/D/'delay/matched').rglob('PROTOCOL.md'))
    expected.update([D+'AMENDMENT.md',N+'measurement/forecast.csv',N+'matched/controls.json'])
    expected.update(p.relative_to(HERE).as_posix() for p in (HERE/T/'checkpoints').glob('*.csv'))
    if (HERE/T/'predictions.csv').exists():
        expected.add(T+'predictions.csv')
    require(seen==expected,'record inventory '+str(sorted(seen^expected)))
    print('Matched',len(rows),'public plans, amendments, forecasts and controls.',flush=True)


def assignments(archive=None):
    """Check scheduled keys including unused reserves and identifiers absent from CSVs."""
    if not __package__:
        sys.path.insert(0,str(ROOT))
    from examples.research.duet.experience.linkage.pivot import study
    from examples.research.duet.experience.headroom.from_birth.transfer import panel
    from examples.research.duet.experience.duplication import run as growth
    from examples.research.duet.experience.natural_ties import run as ties
    from examples.research.duet.experience.natural_ties.matched import run as matched

    from examples.research.duet.experience.duplication.withdrawal import replay
    old = study.run.ref.SEEDS
    seen = growth.origins.recent() | set(old)
    if archive:
        seen.update(growth.origins.historical(archive))
    print('Checking against', len(seen), 'prior identifiers.', flush=True)
    require(growth.origins.fertility.SEEDS[0]==3920000071,'historical assignment')
    for name,n,keys in [
        ('growth',512,growth.SEEDS),
        ('price',256,panel.SEEDS),
        ('conditional',76,[k for v in ties.roster().values() for k in v]),
        ('matched',57,[k for v in matched.assign().values() for k in v]),
        ('linkage',4096,[k for s in old for k in study.run.fields(s)]),
        ('withdrawal',32,replay.FIELDS),
        ('pivot',81920,[k for s in old for f in [s,*study.run.fields(s)] for k in study.keys(s,f)]),
    ]:
        require(len(keys)==len(set(keys))==n,'reservation count '+name)
        shared = seen.intersection(keys)
        require(shared==({3920000071} if name=='price' else set()),'unexpected overlap '+name)
        print(name, n, 'scheduled identifiers, earlier matches', sorted(shared), flush=True)
        seen.update(keys)
    return seen


def check_proposal(keys,known,folder=HERE):
    """Check proposed identifiers against reservations plus known table columns."""
    values = list(keys)
    require(values and len(set(values))==len(values),'empty or repeated proposal')
    require(all(type(x) is int and 0<=x<2**32 for x in values),'outside uint32')
    used = set(known)
    fields = {'seed','origin','key','field','future','next'}
    for path in folder.rglob('*.csv'):
        with path.open(newline='') as src:
            rows = csv.reader(src)
            cols = [i for i,k in enumerate(next(rows,[])) if fields.intersection(k.split('_'))]
            if cols:
                for row in rows:
                    used.update(int(row[i]) for i in cols if i<len(row) and row[i].isdigit())
    overlap = used.intersection(values)
    require(not overlap,'proposed identifiers already in use '+str(sorted(overlap)))
    print('Checked',len(values),'proposed identifiers against',len(used),'known entries.')


def check_prospective(text,known):
    """Scan all Duet CSVs for new proposals. Frozen replays keep their original scope."""
    values = text.splitlines()
    require(all(re.fullmatch(r'[0-9]+',v) for v in values),'one decimal key per line')
    check_proposal(map(int,values),known,folder=HERE.parent)


def check_manifest():
    data = json.loads((ROOT/'SOURCE_MANIFEST.json').read_text())
    count = 0
    for r in data['files']:
        if not r['path'].startswith(HERE.relative_to(ROOT).as_posix()+'/'):
            continue
        blob = (ROOT/r['path']).read_bytes()
        require(len(blob)==r['bytes'] and sha256(blob).hexdigest()==r['sha256'],r['path'])
        count += 1
    require(count>0,'empty inventory')
    print('Checked',count,'research files against the source manifest.',flush=True)


def launch(*args):
    print('Checking',*args,flush=True)
    proc = subprocess.run(args,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    if proc.returncode:
        print(proc.stdout)
        proc.check_returncode()


def python(*args):
    launch(sys.executable,'-BS',*args)


def verify(sections,node):
    checks = {
        'choices':[(C+'tighter.py',),(C+'actual.py',),(C+'residual.py',),(C+'past.py',),
                   (D+'activation/audit.py',),(D+'activation/subsets.py',)],
        'conditional':[(N+'verify.py',)],
        'memory':[(D+script,) for script in (
            'lineage/verify.py','lineage/assembly/verify.py','lineage/function/verify.py',
            'lineage/routes/analyze.py','lineage/natural/verify.py','lineage/phase/verify.py',
            'establishment/audit.py','establishment/replication/replicate.py',
            'establishment/replication/compare.py','feedback/timing/study.py',
            'panel_audit.py','readings/routes/analyze.py','outcomes/period/analyze.py',
            'outcomes/period/fields/analyze.py','outcomes/period/paths/analyze.py',
            'outcomes/period/paths/witness/analyze.py','outcomes/period/votes/analyze.py',
            'delay/verify.py','delay/test_audit.py','delay/matched/audit.py',
            'delay/matched/test_matched.py',
            'delay/matched/readings/audit.py','delay/matched/readings/test_readings.py',
            'delay/matched/balance/audit.py','delay/matched/balance/test_balance.py',
            'delay/matched/signal/audit.py','delay/matched/signal/test_signal.py',
            'delay/matched/routes/audit.py','delay/matched/routes/forecast.py',
            'delay/matched/routes/test_routes.py',
            'delay/matched/switch/audit.py','delay/matched/switch/test_switch.py')],
        'matched':[(N+'matched/verify.py',),(N+'matched/controls.py',),(N+'matched/check_foraging.py',)],
        'growth':[(D+'analyze.py',),(D+'crosscheck.py',),(D+'withdrawal/audit.py',),(D+'withdrawal/rows.py',),(D+'withdrawal/follow.py',),(D+'controls.py',),
                  (D+'activation/audit.py','--panel',HERE/D/'data/panel.csv')],
        'linkage':[(L+'verify.py',),(L+'pivot/audit.py',),
                   *((L+'pivot/'+s+'/analyze.py',) for s in ('dissect','ancestry','histories'))],
        'price':[(T+'checkpoints.py',),(T+'audit.py',),(T+'crosscheck.py',),(T+'sensitivity.py',)],
        'switch':[(T+'switch/audit.py',),(T+'sensitivity.py','--switch',HERE/T/'switch/data'),
                  (T+'crosscheck.py','--switch',HERE/T/'switch/data')],
    }
    for group in sections or checks:
        require(group in checks,'unknown section '+group)
        for script,*args in checks[group]:
            python(HERE/script,*args)
    if not sections:
        modules = ['test_inheritance_studies','duplication.test_duplication','natural_ties.test_natural_ties',
                   'linkage.test_linkage','linkage.pivot.test_pivot','linkage.pivot.test_followups',
                   'linkage.pivot.histories.test_histories','headroom.from_birth.transfer.test_transfer',
                   'headroom.from_birth.transfer.test_overlap','headroom.from_birth.transfer.switch.test_switch']
        python('-m','unittest',*[NAMESPACE+x for x in modules])
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/'reader.html'
        python(HERE/'memory_view/build.py',path)
        require(sha256(path.read_bytes()).hexdigest()==READER,'interactive reader')
    if node:
        for path in ('assay','split','share','background','cross','decisions/check'):
            launch('node',HERE/A/(path+'.mjs'))
        launch('node',HERE/N/'explore.mjs')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--section',action='append',help='choices, conditional, matched, memory, growth, linkage, price or switch')
    cli.add_argument('--history',action='store_true',help='also verify first protocol commits in full public clone')
    cli.add_argument('--node',action='store_true',help='also run the JavaScript enumeration checks')
    cli.add_argument('--archive',type=Path,help='extracted historical evidence data directory')
    cli.add_argument('--propose',type=Path,help='only check prospective keys, one unsigned integer per line')
    opts = cli.parse_args()
    check_manifest()
    protocols(opts.history)
    reserved = assignments(opts.archive)
    if opts.propose:
        check_prospective(opts.propose.read_text(),reserved)
    else:
        verify(opts.section,opts.node)
    print('All requested checks passed.')
