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
    expected.update([D+'AMENDMENT.md',N+'measurement/forecast.csv',N+'matched/controls.json'])
    expected.update(p.relative_to(HERE).as_posix() for p in (HERE/T/'checkpoints').glob('*.csv'))
    require(seen==expected,'record inventory '+str(sorted(seen^expected)))
    print('Matched',len(rows),'public plans, amendments, forecasts and controls.',flush=True)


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
        'choices':[(C+'tighter.py',),(C+'actual.py',),(C+'residual.py',),
                   (D+'activation/audit.py',),(D+'activation/subsets.py',)],
        'conditional':[(N+'verify.py',)],
        'matched':[(N+'matched/verify.py',),(N+'matched/controls.py',),(N+'matched/check_foraging.py',)],
        'growth':[(D+'analyze.py',),(D+'controls.py',),
                  (D+'activation/audit.py','--panel',HERE/D/'data/panel.csv')],
        'linkage':[(L+'verify.py',),(L+'pivot/audit.py',),
                   *((L+'pivot/'+s+'/analyze.py',) for s in ('dissect','ancestry','histories'))],
        'price':[(T+'checkpoints.py',),(T+'audit.py',),(T+'crosscheck.py',)],
        'switch':[(T+'switch/audit.py',),(T+'crosscheck.py','--switch',HERE/T/'switch/data')],
    }
    for group in sections or checks:
        require(group in checks,'unknown section '+group)
        for script,*args in checks[group]:
            python(HERE/script,*args)
    if not sections:
        modules = ['duplication.test_duplication','natural_ties.test_natural_ties',
                   'linkage.test_linkage','linkage.pivot.test_pivot','linkage.pivot.test_followups',
                   'linkage.pivot.histories.test_histories','headroom.from_birth.transfer.test_transfer',
                   'headroom.from_birth.transfer.switch.test_switch']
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
    cli.add_argument('--section',action='append',help='choices, conditional, matched, growth, linkage, price or switch')
    cli.add_argument('--history',action='store_true',help='also verify first protocol commits in full public clone')
    cli.add_argument('--node',action='store_true',help='also run the JavaScript enumeration checks')
    opts = cli.parse_args()
    check_manifest()
    protocols(opts.history)
    verify(opts.section,opts.node)
    print('All requested checks passed.')
