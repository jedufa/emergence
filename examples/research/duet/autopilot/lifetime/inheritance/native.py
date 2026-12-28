"""Replay the surviving historical world and compare its full endpoint histories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import tempfile

from ..transmission import native as n

HERE = Path(__file__).resolve().parent
SEED = 2937091394
SOURCE = n.HERE/'data'/f'{SEED}.json'
check = n.check


def patch(cu, header, directory, alternate):
    n.customize(cu, header, directory, alternate)
    src = directory.parent.parent/'autopilot/lifetime/ancestry/depth.cpp'
    edit = n.opening.replace
    code = src.read_text()
    for before, after in (
        ('    Levels member', '    #include "../inheritance/choices.hpp"\n    Levels member'),
        ('        flow.open(base+".flow");', '        flow.open(base+".flow");\n        prepare(base);'),
        ('        Loop::charge(z,key,scores);', '        Loop::charge(z,key,scores);\n        before_choice(z);'),
        ('        Loop::after(z,tick);', '        after_choice(z);\n        Loop::after(z,tick);'),
        ('            checkpoint(z,label,j);', '            checkpoint(z,label,j);\n'
         '            if (tick==57600 && !last) initial.push_back(z.net[j]);'),
        ('    w.flow.close();', '    w.finish(z,base);\n    w.flow.close();')
    ):
        code = edit(src, code, before, after)
    src.write_text(code)
    code = edit(cu, cu.read_text(), 'int score_capture[7]{};', '''
bool collect_scores=false;
int captures[kCapacity]{},totals[kCapacity][7]{};
int score_capture[7]{};''')
    before = '        if (score > selected_score) {'
    cu.write_text(edit(cu, code, before, '''
        if (collect_scores) {
            totals[slot][action]=score;
            ++captures[slot];
        }
''' + before))


def run(work, mode):
    dest = work/mode
    dest.mkdir(exist_ok=True)
    data = json.loads(SOURCE.read_bytes())
    ref = json.loads(n.d5.RESULT.read_bytes())
    row = next(r for r in n.d5.assignments() if int(r['seed']) == SEED)
    prior = next(r for r in ref['rows'] if r['seed'] == SEED)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        base = Path(tmp)/'archive'
        base.with_suffix('.wanted').write_text(''.join(f'{uid}\n' for uid in sorted(data['last'])))
        exe = n.opening.build(Path(tmp), mode, n.a.HERE/'depth.cpp', customize=patch)
        raw, _ = n.capture(exe, base, row, prior)
        check(sha256(raw).hexdigest() == data['native_sha256'], 'transmission drift')
        (dest/'sources').write_text(n.a.source(exe)+'\n')
        for label in ('choices', 'matches'):
            (dest/label).write_bytes(base.with_suffix('.'+label).read_bytes())
        print(mode, 'archived frames, births, transmissions and actual actions matched', flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True)
    args = cli.parse_args()
    work = args.work.resolve()
    check(work.is_dir() and not work.is_relative_to(n.d5.REPO), 'external workspace required')
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run, work, m) for m in n.d5.MODES]
        for job in jobs:
            job.result()
    for label in ('choices', 'matches'):
        check((work/'main'/label).read_bytes() == (work/'alt'/label).read_bytes(), 'build drift')
