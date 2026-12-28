"""CPU-independent engineering checks and optional audit of the complete private archive."""
import argparse,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def check(*args):
    print('checking',' '.join(args),flush=True)
    subprocess.run([sys.executable,'-B',*args],cwd=ROOT,check=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--archive',action='store_true',help='Audit all bundled evidence, including the fresh paired campaign')
    a=cli.parse_args()
    check('-m','unittest','discover','-s','reliability')
    check('-m','unittest','coordinator.test_mission','hunt.test_hunt','crosscheck.test_crosscheck',
        'series.test_series','origins.test_origins','finder.test_finder','ingest.test_ingest','stream.test_stream','desk.test_render','desk.test_contract')
    check('-m','unittest','inquiry.test_inquiry','inquiry.test_relay','inquiry.test_release','why_check.test_check',
          'causal_native.test_worker.Offline','why_desk.test_render')
    if a.archive:
        check('-m','unittest','discover','-s','validation')
        check('-m','unittest','routing.test_routing','sampling.test_sampling','anti.test_anti')
        check('trace/check.py')
        check('trace/run.py','audit')
        check('-m','unittest','discover','-s','reversals','-t','.')
        check('-m','coordinator.replay','--audit')
        check('-m','stream.measure','samples/A','samples/B','--audit')
        check('-m','desk.compile','--audit')
        check('sampling/run.py','A','B','--audit')
        check('anti/run.py','A','B','--audit')
        for k in ('A','B'):
            check('-m','routing.replay','panels/'+k,'--audit','routing/'+k+'.json')
        check('proof.py','blind')
        for label in ('history','fresh'):
            check('-m','inquiry.release','fieldwork/'+label,'--jobs','6',
                  '--compare','fieldwork/'+label+'/release.json')
        if shutil.which('node'):
            check('-m','desk.check_page','blind/review')
    print('All requested checks passed.')
