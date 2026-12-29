"""Reproduce the two-build audit with automatic deletion of private observations."""
import csv
from hashlib import sha256
from pathlib import Path
import tempfile

from ...consequence import native as base

SEED = base.old.SEED
HERE = Path(__file__).resolve().parent
check = base.check


def selection():
    """Use all parenthood events of the two actors with the longest prior delays."""
    with (HERE.parent/'parents.csv').open() as stream:
        prior = [row for row in csv.DictReader(stream) if int(row['seed']) == SEED]
    prior.sort(key=lambda r: -int(r['delay']))
    actors = list(dict.fromkeys(int(r['uid']) for r in prior))[:2]
    selected = [r for r in prior if int(r['uid']) in actors]
    births = {int(r['uid']): int(r['tick'])-int(r['choice']) for r in selected}
    targets = {int(r['tick']): int(r['uid']) for r in selected}
    check(len(births) == 2 and len(targets) == len(selected) == 3, 'prior selection changed')
    check(all(births[int(r['uid'])]+int(r['choice']) == int(r['tick']) for r in selected),
          'inconsistent birth clock')
    return births, dict(sorted(targets.items()))


BORN, TARGETS = selection()
LAST = {uid: max(t for t, actor in TARGETS.items() if actor == uid) for uid in BORN}


def patch(cu, header, directory, alternate):
    base.patch(cu, header, directory, alternate)
    edit = base.n.opening.replace
    root = directory.parent.parent/'autopilot/lifetime'
    src = root/'ancestry/depth.cpp'
    src.write_text(edit(src, src.read_text(), '    Levels member',
                        '    #include "../retention/parentage/contrast/passages.hpp"\n    Levels member'))
    field = directory.parent/'growth/field.hpp'
    field.write_text(edit(field, field.read_text(),
                          '            observer.forks(z,score,poison,env.minimum);',
                          '            observer.contrast(z,score,poison,env.minimum);'))
    observe = root/'retention/consequence/observe.hpp'
    observe.write_text(edit(observe, observe.read_text(),
                            '    if (!frozen) return;\n    assert(collect_scores && sham);',
                            '    if (!frozen || !sham) return;\n    assert(collect_scores && sham);'))
    src = root/'retention/parentage/contrast/passages.hpp'
    text = src.read_text()
    for name, nums in [('actors', BORN), ('begins', BORN.values()), ('ends', LAST.values()),
                       ('targets', TARGETS), ('owners', TARGETS.values())]:
        text = edit(src, text, '/* '+name+' */', ','.join(map(str, nums)))
    src.write_text(text)


def replay():
    """Run inside a fresh external temporary directory and return only pooled statistics."""
    from .run import analyze

    root = base.n.d5.REPO.resolve()
    temp = Path(tempfile.gettempdir()).resolve()
    if temp.is_relative_to(root):
        temp = Path('/tmp').resolve()
    check(not temp.is_relative_to(root), 'an external temporary directory is required')
    row, = [r for r in base.n.d5.assignments() if int(r['seed']) == SEED]
    stamps, first = {}, None
    for mode in base.n.d5.MODES:
        with tempfile.TemporaryDirectory(prefix='parentage-', dir=temp) as private:
            work = Path(private)
            base.run(work, mode, [row], patch)
            stamps[mode] = (work/mode/'sources').read_text().strip()
            raw = (work/mode/f'{SEED}.forks').read_bytes()
            result = analyze(raw), sha256(raw).hexdigest()
            del raw
            if first is None:
                first = result
            check(result == first, 'observer builds disagree')
    check(len(set(stamps.values())) == 2, 'missing source stamp')
    stats, digest = first
    return dict(counts=stats, hashes=dict(**stamps, observations=digest))
