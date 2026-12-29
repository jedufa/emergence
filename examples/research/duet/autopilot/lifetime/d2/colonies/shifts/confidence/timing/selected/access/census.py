"""One-bit finite-life effects for the fixed 13000136 controller."""
from argparse import ArgumentParser
import csv
import io
import json
from pathlib import Path
import runpy
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARMS = ('between', 'after')
FIELDS = ('survival', 'net', 'expected_ticks', 'overshoot', 'blank_gathers')
TOL = (1e-9, 1e-7)
NAMED = ('strength_2_A', 'gap_reset_2_A')


def check(valid, error):
    if not valid:
        raise ValueError(error)


def records(path):
    with path.open(newline='') as source:
        return list(csv.DictReader(source))


def variants(root):
    base, = [x['code'] for x in records(root/'selected/ledger/population.csv') if x['tagged'] == '1']
    check(base == json.loads((root/'order/edits.json').read_text())['base'], 'starting occupant')
    check(len(base) == 56 and set(base) <= set('01234567'), 'starting table')
    edits = records(root/'order/edits.csv')
    check([int(x['bit']) for x in edits] == list(range(168)), 'proposals')
    neighbors = {}
    for bit, row in enumerate(edits):
        code = format(int(base[::-1], 8) ^ (1 << bit), '056o')[::-1]
        digit = bit//3
        check(row['digit'] == str(digit) and row['old'] == base[digit] and
              row['new'] == code[digit], 'one-bit mapping')
        legal = not set(code[:8]).intersection('25')
        check(legal == (row['result'] != 'rejected'), 'mutation filter')
        if legal:
            neighbors[bit] = code
    check(len(neighbors) == len(set(neighbors.values())) == 160, 'accepted tables')
    return base, edits, neighbors


def simple(root):
    """Compile the 16 existing competitors for the independent probability solver."""
    rivals = runpy.run_path(str(root/'utility/evaluate.py'))['alternatives']
    out = {}
    for label, table in rivals():
        digits = [0]*56
        check(len(table) <= 8, 'comparator size')
        for z, row in enumerate(table):
            for k, (take, low, high) in enumerate(row):
                digits[z] |= take << k
                index = 8+6*z+2*k
                digits[index:index+2] = low, high
        # The all-signed comparator is intentionally allowed the mask 5.
        out[label] = ''.join(map(str, digits))
    check(len(out) == 16 and set(NAMED) <= out.keys(), 'simple opponents')
    return out


def solve(jobs):
    """One deterministic worker. Each input is code, signed horizon, initial energy."""
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work)/'life'
        subprocess.run(['g++', '-std=c++17', '-O3', '-Wall', '-Wextra', '-Werror',
                        str(HERE/'life.cpp'), '-o', str(exe)], check=True)
        request = ''.join(f'{code} {n} {e}\n' for code, n, e in jobs)
        lines = subprocess.check_output([exe], input=request, text=True).splitlines()
    check(len(lines) == len(jobs), 'missing results')
    for line in lines:
        values = list(map(float, line.split()))
        width = len(FIELDS)
        check(len(values) == 2*width, 'wrong output shape')
        yield {arm: tuple(values[i*width:(i+1)*width]) for i, arm in enumerate(ARMS)}


def verify(root, scores):
    aliases = dict(original='original', placement=67, order=100, both='both',
                   strength=NAMED[0], gap_reset=NAMED[1])
    seen, errors = set(), []
    for row in records(root/'selected/isolated.csv'):
        if row['share'] not in ('0', '1'):
            continue
        arm = ARMS[int(row['share'])]
        key = aliases[row['policy']]
        check((key, arm) not in seen, 'duplicate reference')
        seen.add((key, arm))
        result = scores[key][arm]
        errors.extend(abs(result[i]-float(row[field])) for i, field in enumerate(FIELDS[:3]))
    check(len(seen) == 12 and max(errors) < 1e-8, 'isolated mismatch')
    return len(errors)


def statistics(arm, scores, edits, rivals):
    values = {k: v[arm] for k, v in scores.items()}
    keys = [k for k in scores if isinstance(k, int)]
    original = values['original']
    retained = {j for j in keys if edits[j]['result'] == 'retained_both'}
    limits = {'original': ['original'], 'gap_reset': [NAMED[1]],
              'named_best': list(NAMED), 'simple_best': list(rivals)}
    report, success = {}, {}
    for name, candidates in limits.items():
        best = [max(values[k][i] for k in candidates) for i in range(2)]
        hits = [{bit for bit in keys if values[bit][i]-best[i] > TOL[i]} for i in range(2)]
        joint = hits[0] & hits[1]
        success[name] = joint
        report[name] = dict(thresholds={FIELDS[i]: round(best[i], 9) for i in range(2)},
                            leaders={FIELDS[i]: [str(k) for k in candidates
                                                if best[i]-values[k][i] <= TOL[i]]
                                     for i in range(2)},
                            higher_survival=len(hits[0]), higher_net=len(hits[1]),
                            higher_both=len(joint), both_with_splits=len(joint & retained),
                            joint_bits=sorted(joint))
    maxima = {}
    for i, metric in enumerate(FIELDS[:2]):
        high = max(values[j][i] for j in keys)
        ties = [j for j in keys if high-values[j][i] <= TOL[i]]
        maxima[metric] = dict(value=round(high, 9), gain=round(high-original[i], 9), bits=ties)
    ties = sum(all(abs(values[j][i]-original[i]) <= TOL[i] for i in (0, 1)) for j in keys)
    return dict(benchmarks=report, best_neighbor=maxima, tied_original=ties,
                attempted_blank=sum(values[j][-1] > 0 for j in keys)), success


def output(rows):
    buf = io.StringIO()
    csv.writer(buf, lineterminator='\n').writerows(rows)
    return buf.getvalue()


def run(root):
    original, edits, neighbors = variants(root)
    rivals = simple(root)
    both = format(int(original[::-1], 8) ^ (1 << 67) ^ (1 << 100), '056o')[::-1]
    tables = {'original': original, 'both': both, **rivals, **neighbors}
    jobs = [(code, 192, 64) for code in tables.values()]
    scores = dict(zip(tables, solve(jobs), strict=True))
    summary = dict(proposals=168, accepted=len(neighbors),
                   control_numbers_checked=verify(root, scores))
    winners = {}
    for arm in ARMS:
        summary[arm], winners[arm] = statistics(arm, scores, edits, rivals)
    summary['joint_both_ecologies'] = {key: sorted(bits & winners['after'][key])
                                       for key, bits in winners['between'].items()}

    def values(k):
        return [f'{v:.9f}' for arm in ARMS for v in scores[k][arm]]

    cols = [f'{arm}_{field}' for arm in ARMS for field in FIELDS]
    header = list(edits[0])
    rows = [[*header, *cols]]
    for bit, x in enumerate(edits):
        rows.append([*(x[k] for k in header), *(values(bit) if bit in neighbors else ['']*len(cols))])
    controls = [['policy', *cols]]
    for key in ['original', 67, 100, 'both', *rivals]:
        controls.append([{67: 'placement', 100: 'order'}.get(key, key), *values(key)])
    return {'neighbors.csv': output(rows), 'controls.csv': output(controls),
            'summary.json': json.dumps(summary, sort_keys=True, indent=2)+'\n'}


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=ROOT)
    cli.add_argument('--out', type=Path, default=HERE)
    cli.add_argument('--write', action='store_true')
    args = cli.parse_args()
    if args.write:
        args.out.mkdir(parents=True, exist_ok=True)
    for name, text in run(args.root).items():
        target = args.out/name
        if args.write:
            target.write_bytes(text.encode('ascii'))
        check(target.read_bytes() == text.encode('ascii'), name+' differs')
        print(name, len(text))
