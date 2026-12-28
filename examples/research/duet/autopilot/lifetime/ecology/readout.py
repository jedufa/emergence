"""Exploratory post-run stock-feature decomposition. No live trajectories are changed."""
import argparse
import json

from examples.research.duet.autopilot.lifetime.ecology import supply

e = supply.e


def replace_inputs(base, trial, policy, channels):
    """Same private and physiological state, swapping only named score inputs."""
    return [v + sum(policy[16*k+f] * (trial['features'][f]-base['features'][f]) for f in channels)
            for k, v in enumerate(base['scores'])]


def count_splits(reference, trial, policy, counts):
    for old, new in zip(reference, trial):
        if old['action'] == new['action']:
            continue
        joint = replace_inputs(old, new, policy, [3, 15])
        e.check(joint == new['scores'], 'stock inputs cannot explain first split')
        counts['pairs_with_split'] += 1
        counts['left_gather'] += old['action'] == 5 and new['action'] != 5
        counts['before_first_action'] += old['tick'] == e.ENTRY
        for f in (3, 15):
            scores = replace_inputs(old, new, policy, [f])
            act = scores.index(max(scores))
            counts[f'feature{f}_matches'] += act == new['action']
            counts[f'feature{f}_changed'] += act != old['action']
        break


def summarize(archive, reference, records):
    result = dict(pairs_with_split=0, left_gather=0, before_first_action=0, feature3_matches=0,
                  feature15_matches=0, feature3_changed=0, feature15_changed=0)
    after = [dict(live=0, gather=0, rest=0) for _ in range(2)]
    complete = with_harvest = both = reset_changed_action = 0
    for origin, base, trial in zip(archive, reference, records, strict=True):
        a, b, _, pairs = e.schedule(origin['seed'])
        left, right = e.audit(base, origin), e.audit(trial, origin)
        for key, path in right.items():
            if path:
                count_splits(left[key], path, trial['person']['policy'], result)
            if key[1] != 'switch':
                continue
            actions = [d['action'] for d in path]
            reset_changed_action += actions != [d['action'] for d in right[key[0], 'reset']]
            for i, t in enumerate((a, a+b)):
                window = actions[t:t+16]
                after[i]['live'] += len(window)
                after[i]['gather'] += window.count(5)
                after[i]['rest'] += window.count(0)
            if len(actions) == len(pairs):
                complete += 1
                with_harvest += 5 in actions
                both += all({0, 5} <= set(actions[t:t+16]) for t in (a, a+b))
    return dict(first_changes=result,
                switched=dict(complete=complete, complete_with_any_gather=with_harvest,
                              complete_with_both_actions_in_both_windows=both,
                              post_change=after, reset_changed_action=reset_changed_action))


def inspect(folder):
    stock = supply.verify(folder)
    archive = e.assignments()

    def load(path):
        return [json.loads(line) for line in path.read_bytes().splitlines()]

    base = load(e.HERE/'data/receipts.jsonl')
    report = dict(protocol='duet.ecology.stock.readout.v1', scope='exploratory score swaps only',
                  reference_sha256=stock['reference_sha256'],
                  reference=summarize(archive, base, base), fixed={})
    for level in supply.LEVELS:
        report['fixed'][str(level)] = summarize(archive, base, load(folder/f'stock{level}.jsonl'))
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record', action='store_true')
    args = cli.parse_args()
    folder = e.HERE/'stock'
    path = folder/'readout.json'
    result = inspect(folder)
    body = (json.dumps(result, indent=2, sort_keys=True)+'\n').encode()
    if args.record:
        e.late.save(path, body)
    e.check(body == path.read_bytes(), 'readout result drift')
    print(result['protocol'], sum(r['first_changes']['pairs_with_split'] for r in result['fixed'].values()),
          'first differences explained by the two stock inputs')
