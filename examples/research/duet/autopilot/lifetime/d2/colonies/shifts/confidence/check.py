"""Recompute the deposited measurements. Population reruns have separate drivers."""
import argparse
import subprocess
import sys
import time

MODULE=__package__


def run(which):
    start=time.monotonic()
    def task(name,*arguments):
        print(f'{time.monotonic()-start:8.2f}',name,*arguments,flush=True)
        subprocess.run([sys.executable,'-BS','-m',MODULE+'.'+name,*arguments],
                       check=True,stdout=subprocess.DEVNULL)
    if which in ('all','cohorts'):
        task('diagnose')
        task('independent')
        for args in ((),('--repeat',)):
            for key in ('report','controls','richer.report','richer.confirm','richer.search',
                        'richer.benefit'):
                task(key,*args)
    if which in ('all','extra'):
        for args in ((),('--repeat',)):
            task('richer.reliable.report',*args)
            task('richer.four.report',*args)
            task('richer.four.neighbors',*args)
    if which in ('all','mechanism'):
        task('richer.natural')
        task('richer.families')
        task('richer.balance','--replay')
        task('richer.equivalent')
        task('richer.intervene')
        task('richer.benefit','--parent')
        task('richer.stability')
        task('richer.pauses')
        task('richer.hold')
        task('richer.transfer')
    if which in ('all','competitions'):
        for key in ('arena.report','fork.report','gapfork.report','window.model','window.competition','window.establish',
                    'window.paired'):
            task('richer.'+key)
    if which in ('all','bridge'):
        task('native.report')
    print(which,'passed',round(time.monotonic()-start,1),flush=True)


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('part',nargs='?',default='all',
                     choices=['all','cohorts','extra','mechanism','competitions','bridge'])
    run(cli.parse_args().part)
