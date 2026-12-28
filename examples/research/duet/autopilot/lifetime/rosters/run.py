"""Whole-roster v1 audit. Reuse fixed origin schedules for every eligible UID."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import time

from . import actors, capture, records, screen
from .capture import HERE, census, check, digest, emit, save
from .screen import q

VERSION = 'duet.rosters.v1'
OUTPUT = HERE/'data'


def paired_counts(pair):
    probes = pair['probes']
    histories = [pair['branches'][k] for k in q.HISTORIES]
    return [*(sum(g[k] for g in probes) for k in ('hidden', 'scores', 'switches')),
            *(g['both_correct'] for g in probes), *(min(b['post']) for b in histories),
            *(min(b['last']) for b in histories)]


def quality(values):
    _, _, _, a, b, p, r, u, v = values
    return min(a, b), a+b, min(p, r), min(u, v)


def qualifies(values):
    gap, _, post, last = quality(values)
    return gap >= 3 and post >= 12 and last >= 6


def scores(row, plan, original, caps, verifier):
    codes, measures, exact = [], [], []
    paired_hash = sha256()
    draws = {u: draw for u, _, _, draw in row['roster']}
    best, example = None, None
    for cap in caps:
        uid = int(cap['agent'])
        chosen = uid == original['uid']
        stage, ceiling = screen.filter_model(cap, plan)
        codes.append(stage)
        pair = actors.both_histories(plan, cap, verifier)
        paired_hash.update(emit((uid, pair)))
        v = paired_counts(pair)
        measures.append(v)
        check(qualifies(v) == pair['screen'], 'paired summary disagreement')
        check(not pair['screen'] or stage in screen.REPLAY, 'invalid exclusion')
        check(ceiling['gap_both'] or not sum(v[3:5]), 'structural bound violated')
        if chosen or stage in screen.REPLAY:
            record, message, truth = screen.exact(cap, plan, stage, original, pair)
            verifier.verify(message, truth)
            exact.append(record)
        if not chosen:
            key = (*quality(v), -draws[uid], -uid)
            if best is None or key > best:
                best = key
                example = dict(uid=uid, **pair)
    return dict(codes=''.join(codes), measures=measures, full=exact,
                paired_sha256=paired_hash.hexdigest(), best=example)


def individual(stage, v):
    hidden, changed, switches, a, b, p, r, u, w = v
    check(stage in screen.STAGES and all(type(x) is int for x in v)
          and 0 <= a <= 4 and 0 <= b <= 4 and a+b <= switches <= changed <= hidden <= 8
          and 0 <= min(u, w) <= max(u, w) <= 8 and u <= p <= u+8 and w <= r <= w+8,
          'paired count range')
    return dict(eligible=1, **{name:int(stage == c) for c, name in screen.STAGES.items()},
                both=int(stage != 'N'), gap_both=int(stage not in 'NG'),
                unresolved=int(stage in screen.REPLAY),
                hidden=int(hidden > 0), scores=int(changed > 0), switches=int(switches > 0),
                any_joint=int(a+b > 0), joint_each=int(min(a, b) > 0),
                gap_pass=int(min(a, b) >= 3), informative_accuracy=int(p >= 12 and u >= 6),
                accuracy_pass=int(min(p, r) >= 12 and min(u, w) >= 6), flags=int(qualifies(v)))


def describe(row, original, result):
    ids = [u for u, _, _, _ in row['roster']]
    draws = {u: draw for u, _, _, draw in row['roster']}
    rank = original['uid']
    j = ids.index(rank)
    check(j == min(range(len(ids)), key=lambda k: (draws[ids[k]], ids[k])), 'chosen index')
    view = dict(ranked=Counter(), additional=Counter(), all=Counter())
    codes, measures, full = result['codes'], result['measures'], iter(result['full'])
    check(measures[j] == paired_counts(original), 'historical paired measurements changed')
    candidates, exact = [], []
    for uid, code, v in zip(ids, codes, measures, strict=True):
        group = 'ranked' if uid == rank else 'additional'
        counts = individual(code, v)
        counts.update(full=int(uid == rank or code in screen.REPLAY), with_margins=0)
        if uid != rank:
            candidates.append((*quality(v), -draws[uid], -uid))
        check(not counts['flags'] or code in screen.REPLAY, 'flagged exclusion')
        check(counts['gap_both'] or not counts['any_joint'], 'impossible joint response')
        if counts['full']:
            r = next(full, None)
            check(r and (r['uid'], r['stage'], r['ranked']) == (uid, code, uid == rank)
                  and r['screen'] == qualifies(v) and r['switches'] == v[2]
                  and r['joint'] == v[3:5] and list(map(min, r['post'])) == v[5:7]
                  and list(map(min, r['last'])) == v[7:9], 'full replay coverage')
            counts['with_margins'] = int(r['screen'] and r['margins']['passes'])
            if uid != rank:
                exact.append(r)
        view[group].update(counts)
        view['all'].update(counts)
    check(next(full, None) is None and len(ids) == row['eligible'], 'extra full replay')
    best = result['best']
    if candidates:
        winner = -max(candidates)[-1]
        check(best['uid'] == winner and paired_counts(best) == measures[ids.index(winner)]
              and best['screen'] == qualifies(paired_counts(best)), 'best paired example')
    else:
        check(best is None, 'example without another member')
    top = min(exact, key=lambda r: screen.rank_key(r, draws)) if exact else None
    return view, dict(ranked_uid=rank, ranked_stage=codes[j], best_exact=top['uid'] if top else '',
                      best_other=best['uid'] if best else '',
                      better=int(bool(best) and quality(paired_counts(best)) > quality(measures[j])))


def consolidate(results, family):
    assigned = len(results)
    live = [(view, extra) for status, view, extra in results if status == 'tested']
    summary = dict(assigned=assigned, populated=len(live),
                   lost=sum(status == 'lost' for status, _, _ in results),
                   ineligible=sum(status == 'ineligible' for status, _, _ in results),
                   better_than_ranked=sum(extra['better'] for _, extra in live))
    for label in ('ranked', 'additional', 'all'):
        counts, origins = Counter(), Counter()
        for view, _ in live:
            counts.update(view[label])
            origins.update({k: int(v > 0) for k, v in view[label].items()})
        summary[label] = dict(individuals=dict(counts), origins=dict(origins))
    check((len(live), summary['all']['individuals']['eligible']) == capture.EXPECTED[family]
          and assigned == len(live)+summary['lost']+summary['ineligible'] == 256,
          'origin accounting')
    return summary


def csv_rows(rows):
    text = StringIO(newline='')
    fields = list(dict.fromkeys(k for row in rows for k in row))
    writer = csv.DictWriter(text, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return text.getvalue().encode()


def generate(folder, work=None, native=False, record=False):
    panel = capture.panel()
    regenerate = bool(work) or native
    outputs = {}
    source = work or folder
    modes = [m for m in census.BUILDS if (source/f'{m}.sources').is_file()]
    check('main' in modes, 'missing development')
    for mode in modes:
        outputs[f'{mode}.sources'] = (source/f'{mode}.sources').read_bytes()
    if work:
        proofs = (work/'main.jsonl').read_bytes()
        for mode in modes:
            check((work/f'{mode}.jsonl').read_bytes() == proofs, 'alternate development drift')
        proofs = iter(map(json.loads, proofs.splitlines()))
    else:
        prior = json.loads((folder/'summary.json').read_bytes())
        if not native:
            for mode in census.BUILDS:
                outputs[f'actor-{mode}.sources'] = (folder/f'actor-{mode}.sources').read_bytes()

    worlds = []
    summary = dict(version=VERSION, development=modes, actor_builds=list(census.BUILDS),
                   scope='same-origin exploratory screen, fixed detached scores',
                   families={}, columns=['hidden', 'scores', 'switches', 'joint28', 'joint48',
                                         'min_post', 'opposite_min_post', 'min_last', 'opposite_min_last'])
    start = time.monotonic()
    with ExitStack() as stack:
        if regenerate:
            verifier = actors.Actors(stack, outputs, True)
        for family in census.FAMILIES:
            results, pages = [], {}
            n = 0
            for seed, (kind, row, original) in panel.items():
                if kind != family:
                    continue
                status = original['status']
                world = dict(family=family, seed=seed, status=status)
                if not row['roster']:
                    results.append((status, None, None))
                    worlds.append(world)
                    continue
                name = f'{family}-{1+n//16}.jsonl'
                if name not in pages:
                    pages[name] = [] if work else [json.loads(s) for s in (folder/name).read_bytes().splitlines()]
                if work:
                    snapshot = records.pack(work, row, next(proofs))
                    pages[name].append(snapshot)
                else:
                    snapshot = pages[name][n%16]
                caps = records.unpack(snapshot, row)
                plan = q.schedule(seed, family)
                check(emit(vars(plan)) == emit(original['schedule']), 'schedule drift')
                if regenerate:
                    snapshot['result'] = scores(row, plan, original, caps, verifier)
                view, extra = describe(row, original, snapshot['result'])
                results.append((status, view, extra))
                worlds.append(dict(world, **extra, **view['all']))
                n += 1
                if regenerate and (n % 8 == 0 or n == capture.EXPECTED[family][0]):
                    print(family, n, 'worlds', round(time.monotonic()-start, 1), 's', flush=True)
            check(sum(map(len, pages.values())) == n, 'snapshot page coverage')
            for name, entries in pages.items():
                outputs[name] = b''.join(map(emit, entries))
            summary['families'][family] = consolidate(results, family)
        if work:
            check(next(proofs, None) is None, 'extra development receipts')
        summary['actor'] = verifier.receipt() if regenerate else prior['actor']
    outputs['origins.csv'] = csv_rows(worlds)
    summary['sha256'] = {name: digest(raw) for name, raw in outputs.items()}
    for name in ('PLAN.md', 'PAIRS.md'):
        summary['sha256'][name] = digest((HERE/name).read_bytes())
    outputs['summary.json'] = (json.dumps(summary, indent=2, sort_keys=True)+'\n').encode()
    if record:
        folder.mkdir(exist_ok=True, parents=True)
        for name, raw in outputs.items():
            save(folder/name, raw)
    for name, raw in outputs.items():
        check((folder/name).read_bytes() == raw, 'stored evidence drift: ' + name)
    return summary


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--folder', type=Path, default=OUTPUT)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--work', type=Path, help='captured development cache, rerun both actors')
    mode.add_argument('--native', action='store_true', help='rerun both actors on saved snapshots')
    cli.add_argument('--record', action='store_true', help='save new byte-stable records')
    args = cli.parse_args()
    check(not args.record or args.work, 'record needs development evidence')
    report = generate(args.folder, args.work, args.native, args.record)
    for family, result in report['families'].items():
        print(family, result['all'])
