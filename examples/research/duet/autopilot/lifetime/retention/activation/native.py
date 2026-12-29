"""Re-observe only the original population in the two archived native builds."""
import argparse
import json
from pathlib import Path
import tempfile

from ...inheritance import native as base
from .cohort import check, digest, identify, r

n = base.n


def patch(cu, header, directory, alternate):
    base.patch(cu, header, directory, alternate)
    root = directory.parent.parent/'autopilot/lifetime'
    edit = n.opening.replace
    src = root/'ancestry/depth.cpp'
    code = src.read_text()
    for before, after in (
        ('    Levels member', '    #include "../retention/activation/probe.hpp"\n    Levels member'),
        ('        prepare(base);', '        prepare(base);\n        start_observing(base);'),
        ('        before_choice(z);', '        before_choice(z);\n        note_state(z);'),
        ('        after_choice(z);', '        note_choice(z,tick);\n        after_choice(z);'),
        ('    w.finish(z,base);', '    w.finish(z,base);\n    w.stop_observing();')
    ):
        code = edit(src, code, before, after)
    src.write_text(code)
    src = root/'inheritance/choices.hpp'
    src.write_text(edit(src, src.read_text(), 'if (now<72000-512) return;',
                                               'if (now<57600) return;'))


def observe(tmp, mode, cohort):
    archive = cohort.archive
    ref = json.loads(n.d5.RESULT.read_bytes())
    check(digest(n.d5.PANEL.read_bytes())==ref['panel_sha256'], 'panel')
    row = next(x for x in n.d5.assignments() if int(x['seed']) == base.SEED)
    prior = next(x for x in ref['rows'] if x['seed'] == base.SEED)
    original = json.loads((r.source.DATA/'summary.json').read_bytes())
    path = tmp/'archive'
    for name,ids in (('wanted',sorted(archive['last'])), ('observe',cohort.subjects)):
        path.with_suffix('.'+name).write_text(''.join(f'{uid}\n' for uid in ids))
    exe = n.opening.build(tmp, mode, n.a.HERE/'depth.cpp', customize=patch)
    flow, _ = n.capture(exe, path, row, prior)
    check(digest(flow)==archive['native_sha256'], 'transmission drift')
    for key, target in (('choices',original['choices']), ('matches',original['hashes']['matches.txt'])):
        check(digest(path.with_suffix('.'+key).read_bytes())==target, 'endpoint drift '+key)
    parents = path.with_suffix('.parents').read_bytes()
    born = []
    for tick,slot,i,p,q in n.PARENTS.iter_unpack(parents):
        if tick>57600:
            j = len(born)
            check(i==archive['first_child']+j and (p,q)==tuple(x//2 for x in archive['donors'][j]),
                  'child membership')
            born.append(tick)
    check(len(born)==len(archive['donors']) and born==sorted(born) and born[-1]<=72000,
          'birth clock')
    print(mode, 'all historical frame, lineage and choice hashes matched', flush=True)
    tape = path.with_suffix('.active').read_bytes()
    ticks = ''.join(f'{t}\n' for t in born).encode()
    return n.a.source(exe), tape, ticks


def replay(work):
    check(work.is_dir() and not work.resolve().is_relative_to(n.d5.REPO), 'external workspace required')
    cohort = identify()
    sources, first = {}, None
    for mode in n.d5.MODES:
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            stamp, tape, ticks = observe(Path(tmp), mode, cohort)
        sources[mode] = stamp
        if first is None:
            first = (tape,ticks)
        check(first==(tape,ticks), 'build drift')
    check(len(set(sources.values()))==2, 'independent sources')
    meta = dict(sources=sources, active=digest(tape), births=digest(ticks))
    for name, content in (('active',tape),('births',ticks),('native.json',json.dumps(meta).encode())):
        (work/name).write_bytes(content)
    print('Both builds agreed on', len(tape.splitlines()), 'decisions')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work', type=Path, required=True)
    replay(cli.parse_args().work)
