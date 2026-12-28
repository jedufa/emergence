"""Compile the study without altering the archived CPU source."""
from pathlib import Path
import subprocess,tempfile,hashlib,sys
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'baseline'
VOTE=BASE/'native/examples/research/duet/experience/filters/vote.cpp'
FLAGS=['-O3','-std=c++20','-fno-strict-aliasing','-DDUET_UNITS=2']
def sha(b): return hashlib.sha256(b).hexdigest()
def source_id():
    h=hashlib.sha256()
    for f in [*(sorted(p for p in (BASE/'native').rglob('*') if p.is_file())),
              BASE/'engine.py',BASE/'columns.json',Path(__file__).resolve(),ROOT/'prospect/native.cpp']:
        h.update(str(f.relative_to(ROOT)).encode()+b'\0'+hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()
def build(exe,flags=FLAGS,driver=ROOT/'prospect/native.cpp'):
    exe=Path(exe).resolve()
    exe.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
        tmp=Path(tmp)
        body,main=VOTE.read_text().split('int main(int argc,char** argv)')
        (tmp/'vote_body.hpp').write_text(body)
        subprocess.run(['g++',*flags,'-I',str(tmp),'-I',str(VOTE.parent),str(driver),'-o',str(tmp/'worker')],check=True)
        (tmp/'worker').replace(exe)
    return exe
if __name__=='__main__': print(build(sys.argv[1]),source_id())
