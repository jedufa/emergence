"""Exploratory post-run audit of informative-only accuracy and unchanged mapping."""
import argparse
import json

from . import capture, records, run, screen
from .capture import check, digest, emit, save


def inspect(folder=run.OUTPUT):
    panel = capture.panel()
    cases, covered = [], set()
    for path in sorted(folder.glob('*.jsonl')):
        for line in path.read_bytes().splitlines():
            blob = json.loads(line)
            result = blob['result']
            seed = blob['seed']
            family, row, _ = panel[seed]
            check(seed not in covered, 'duplicate origin')
            covered.add(seed)
            chosen = [i for i, v in enumerate(result['measures']) if v[5] >= 12 and v[7] >= 6]
            if not chosen:
                continue
            caps = records.unpack(blob, row)
            full = {entry['uid']: entry for entry in result['full']}
            for i in chosen:
                cap = caps[i]
                uid = int(cap['agent'])
                strands, width, _, _, base, gain = screen.native.p.decode(cap)
                net = screen.observer.Controller(*strands, base, gain)
                review = screen.observer.assess(family, seed, net, tuple(records.vector(cap['factual_hidden'])))
                check(run.paired_counts(review) == result['measures'][i] and
                      digest(emit(review)) == full[uid]['reader_sha256'], 'control replay drift')
                b = review['branches']
                info = b['informative']
                cases.append(dict(family=family, seed=seed, uid=uid, width=width,
                                  informative=info['post'], opposite=b['opposite']['post'],
                                  noise=b['noise']['post'], noise_accuracy=screen.observer.accuracy(b['noise']),
                                  steady_identical=info['actions'] == b['steady']['actions'],
                                  gap_hits=[p['both_correct'] for p in review['probes']]))
    check(covered == {s for s, (_, row, _) in panel.items() if row['roster']}, 'case coverage')
    return dict(scope='post hoc check of informative-only accuracy in the fixed panel', cases=cases,
                origins=len({r['seed'] for r in cases}), selected=len(cases),
                identical=sum(c['steady_identical'] for c in cases),
                noise_accuracy=sum(c['noise_accuracy'] for c in cases))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record', action='store_true')
    args = cli.parse_args()
    result = inspect()
    path = run.OUTPUT/'countercheck.json'
    body = (json.dumps(result, indent=2, sort_keys=True)+'\n').encode()
    if args.record:
        save(path, body)
    check(path.read_bytes() == body, 'control receipt drift')
    print({k:v for k, v in result.items() if k != 'cases'})
