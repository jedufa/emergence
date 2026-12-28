"""Stage the pinned CPU replay in an ignored directory. Never patch the live engine."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
NATIVE = HERE / 'baseline/native'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify(root, records, column):
    for name, pair in records.items():
        p = root / name
        if not p.is_file() or p.is_symlink() or digest(p) != pair[column]:
            raise ValueError(f'Native file changed or unavailable: {name}')

def stage():
    records = json.loads((HERE / 'native.json').read_text())
    if not NATIVE.exists():
        verify(REPO, records, 0)
        with tempfile.TemporaryDirectory(dir=NATIVE.parent) as tmp:
            tree = Path(tmp) / 'source'
            for name in records:
                dest = tree / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(REPO / name, dest)
            subprocess.run(['patch', '--batch', '--forward', '--fuzz=0', '-p1',
                            '-i', str(HERE / 'native.patch')], cwd=tree, check=True)
            verify(tree, records, 1)
            tree.rename(NATIVE)
    verify(NATIVE, records, 1)
    if {str(p.relative_to(NATIVE)) for p in NATIVE.rglob('*') if p.is_file()} != set(records):
        raise ValueError('Unexpected material in the staged native directory')
    print(f'Checked all {len(records)} staged CPU replay sources and notices')

if __name__ == '__main__':
    stage()
