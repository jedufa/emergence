"""Reproduce the fixed five-stock pilot and attach read-only choice diagnostics."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import tempfile

from ...ecology import supply
from ...living import native as n, measure

e, check, digest = n.e, n.check, n.digest
HERE = Path(__file__).resolve().parent
SOURCE = e.HERE/'probe.cpp'
EXTRAS = ['census.py', '../living/PLAN.md', '../living/native.py',
          '../ecology/run.py', '../longitudinal/run.py']


def pilot():
    supply.verify(e.HERE/'stock')
    stock = {}
    for level in n.STOCKS:
        path = (e.HERE/'data/receipts.jsonl' if level == 'abundant' else
                e.HERE/f'stock/stock{level}.jsonl')
        stock[level] = [json.loads(line) for line in path.read_bytes().splitlines()]
    return [(archive, dict(zip(n.STOCKS, observations, strict=True)))
            for archive, *observations in zip(e.assignments(), *stock.values(), strict=True)]


def build(folder, mode):
    def customize(cu, header, directory, alternate):
        n.customize(cu, header, directory, alternate)
        stamp = n.census.stamp(folder/mode, mode, SOURCE, EXTRAS)
        check(stamp == (n.HERE/f'data/{mode}.sources').read_bytes(), 'historical source drift')
        edit = e.opening.replace
        token = 'int score_capture[7]{};'
        text = edit(cu, cu.read_text(), token, token+'\nstd::uint8_t* snapshot_target=nullptr;')
        token = '        ++live_score.calls;'
        cu.write_text(edit(cu, text, token,
                           token+'\n        if (snapshot_target) std::memcpy(snapshot_target,row,kStateBytes);'))
        src = directory.parent.parent/'autopilot/lifetime/ecology/probe.cpp'
        token = 'int target_stock;'
        text = edit(src, src.read_text(), token, token+'\n'+(HERE/'observe.hpp').read_text())
        token = '            decision(*fork,*w,env,j,arm==neutral ? 0 : cue[t],good);'
        text = edit(src, text, token, '''
            const bool collect=arm==reversal || arm==reset_private;
            if (collect) crossed::before(*fork,j,initial,arm==reset_private,t);
''' + token + '''
            if (collect) crossed::after();''')
        token = '        one_stock(*initial,parent);'
        src.write_text('#include <cstring>\n'+edit(src, text, token, token+'\n        crossed::finish(level);'))

    return e.opening.build(folder, mode, SOURCE, customize=customize)


def collect(exe, item):
    archive, expected = item
    with tempfile.TemporaryDirectory(dir=exe.parent) as scratch:
        frame = Path(scratch)/'world'
        child = subprocess.run([exe, frame], input=n.message(archive),
                               capture_output=True, timeout=300)
        check(child.returncode == 0, 'native observer failed')
        regular, corners = [], []
        for line in child.stdout.splitlines(keepends=True):
            (corners if line.startswith(b'cross ') else regular).append(line)
        sections = n.verify(b''.join(regular), archive, digest(frame.with_suffix('.entry').read_bytes()),
                            digest(frame.with_suffix('.entry.prior').read_bytes()))
    for level, lines in sections.items():
        record = measure.parse(lines, archive)
        raw = b''.join(regular[:3])+('\n'.join(lines)+'\n').encode()
        check(dict(record, raw_sha256=digest(raw)) == expected[level], 'pilot history drift')
    return b''.join(corners)


def observe(items, expected, workers=2):
    check(1 <= workers <= 4, 'worker count')
    sources = {}
    for mode in ('main', 'alt'):
        with tempfile.TemporaryDirectory() as tmp:
            exe = build(Path(tmp), mode)
            sources[mode] = e.source_hash(exe)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(lambda item: collect(exe, item), items))
            check(results == expected, 'native and scalar corners differ')
            print(mode, 'verified all pilot histories and scores', flush=True)
    check(len(set(sources.values())) == 2, 'distinct historical builds')
    return dict(sources=sources, observer_sha256=digest((HERE/'observe.hpp').read_bytes()),
                crossed_sha256=digest(b''.join(expected)))
