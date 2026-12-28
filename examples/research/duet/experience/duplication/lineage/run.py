"""Reproduce the selected copy history, trace row 2 and partition its marks."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[5]))
from examples.research.duet.experience.duplication.withdrawal import replay as w

SEED, MODE = 3957669562, 1
SUFFIXES = ['', '.entry', '.0', '.1', '.2']
KINDS = {1:'third', 2:'complement', 3:'sensor', 4:'links'}


def customize(cu, level, directory, alternate):
    path = directory.parent/'duplication/world.cpp'
    path.write_text(w.r.opening.replace(path,path.read_text(),
                                      'int main(int argc,char** argv)',
                                      'int archived_duplication_main(int argc,char** argv)'))


def run(folder, mode):
    folder.mkdir()
    with tempfile.TemporaryDirectory() as work:
        exe = w.r.opening.build(Path(work), mode, HERE/'trace.cpp',customize=customize)
        print('Compiled CPU observer', mode, flush=True)
        base = folder/'frame'
        start = time.monotonic()
        result = subprocess.run([exe, base], input=f'{SEED} {MODE}\n',
                                capture_output=True, text=True)
        (folder/'stdout.txt').write_text(result.stdout)
        (folder/'stderr.txt').write_text(result.stderr)
        w.require(result.returncode == 0, f'CPU observer failed: {result.stderr[-2000:]}')
        first, *splits = list(csv.reader(result.stdout.splitlines()))
        def digest(suffix):
            return sha256(Path(str(base)+suffix).read_bytes()).hexdigest()
        first.extend(map(digest, SUFFIXES))
        ref = w.reference()[(SEED, MODE)]
        w.require(first == list(map(str, ref.values())), 'historical state or result drift')
        historic = {}
        with (HERE.parent/'withdrawal/rows.csv').open() as f:
            for r in csv.reader(f):
                if r[:3] == [str(SEED),str(MODE),'2']:
                    historic[int(r[3])+1] = r[4:]
        w.require(len(splits)==4, 'missing split')
        out = []
        for r in splits:
            k = int(r[0])
            r.append(digest('.split'+str(k)+'.2'))
            if k<=2:
                w.require(r[1:] == historic[k], 'historical row control drift')
            out.append([KINDS[k],*r[1:]])
        w.require(int(out[2][1])+int(out[3][1]) == 365, 'not a partition')
        (folder/'splits.csv').write_bytes(w.a.encode(
            ['treatment','entries','agents',*w.r.MEASURES,'sha256'],out))
        (folder/'verified.txt').write_text(
            'Exact historical metrics and five state hashes; both row controls exact.\n'
            f'Build={mode}; elapsed_seconds={time.monotonic()-start:.3f}\n')
        print('Verified historical metrics, five hashes and both row controls.',flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--mode',choices=['main','alt'],default='main')
    a = p.parse_args()
    run(a.out,a.mode)
