"""Private W32 tapes and public population checks for isolated transfers."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from struct import unpack_from
import subprocess
from tempfile import TemporaryDirectory
import time

from . import audit, functional, run as r
from .garden_verify import draw, fee_draw, fold
from .subjects_audit import decode

SIZES = {'discovery': 7, 'replication': 8}
RATES = (4, 8, 16)
MODES = ('intact', 'latest', 'two')
END = 'ticks alive earned lost gathers risk good bad altered paid'.split()
COUNTS = END + ('energy health net living_energy gained moves travel attack_attempts '
                'post_meals post_bad eligible eligible_bad zero_width private_score different '
                'gain_only loss_only diverged first_change_sum').split()
PAIRED = 'alive_up alive_down living_up living_down alive_all gained_all'.split()
COLS = ['cohort','seed','rate','mode','hazard_sites','trials',*COUNTS,*PAIRED]


def inputs():
    parents, cases = {}, []
    for cohort, n in SIZES.items():
        path, rows = functional.inputs(r.HERE/'data'/cohort/'structure', cohort)
        selected = [x for x in rows if int(x['entry_active'])]
        r.require(len(rows) == 64 and len(selected) == n, 'entrant coverage')
        parents[cohort] = r.digest(path)
        cases.extend((cohort, x) for x in selected)
    return parents, cases


def sample(frame, root):
    seed = root['seed']
    roster = decode(frame)
    ids = unpack_from('<512Q', frame, 32000)
    slots = {ids[j]: j for j in roster}
    r.require(len(slots) == len(roster) == int(root['entry_active']) >= 16, 'roster')
    def first(values, label, n):
        def rank(v):
            return sha256(f'd4/portability/v1/{label}/{seed}/{v}'.encode()).digest(), v
        return sorted(values, key=rank)[:n]
    return (first(range(1024), 'site', 4),
            [(slots[u], u, len(roster[slots[u]][1])) for u in first(slots, 'donor', 16)])


def hazards(root):
    key = int(root['field']), 1
    def order(n, domain):
        p = list(range(n))
        for j in range(n, 1, -1):
            attempt = 0
            while True:
                x = fold(draw(key, domain, j-1, attempt))
                if x >= 2**32 % j:
                    break
                attempt += 1
            p[j-1], p[x % j] = p[x % j], p[j-1]
        return p
    sites, ring = order(1024, 0xd4000020), order(256, 0xd4000004)
    bad = [int(fold(draw(key, 0xd4000001, p, 0)) % 1024 < 384) for p in ring]
    indices = [ring.index(16*(s//64)+(s % 32)//2) for s in sites]
    table = [bytes(bad[(p+i) % 256] for p in indices) for i in range(192//min(RATES))]
    r.require(all(sum(a) == int(root['hazards_high']) for a in table), 'risk prevalence')
    return table


def trial(lines, rate, mode, width, site, fees, risk, trait, terrain, reference):
    x, path = Counter(), []
    energy, health, prior, debit = 30, 100, 0, 0
    for t in range(192):
        step = tuple(map(int, next(lines).split()))
        src, stock, bad, fee, a, bite, extra, e, hp, live, altered, changed, other = step
        row, col = divmod(src, 32)
        r.require(src == site and 0 <= a <= 6 and 0 <= stock <= 159 and
                  fee == int(fees[t] < width) and bad == risk[t//rate][site], 'fixture')
        site = ((row+(0,-1,0,1,0,0,0)[a]) % 32)*32+(col+(0,0,1,0,-1,0,0)[a]) % 32
        move = 1 <= a <= 4
        r.require(extra == (1+terrain[site]+(trait(1) & 1) if move else 0)
                  and bite == ((1-2*bad)*min(stock,4+(trait(2) & 3)) if a == 5 else 0)
                  and e == energy-fee-(a != 0)-extra+bite and hp <= health
                  and live == (e > 0 and hp > 0), 'physical ledger')
        if mode and not x['diverged']:
            r.require(t < len(reference) and reference[t][:4] == step[:4], 'unmatched copy')
            if a != reference[t][4]:
                r.require(t > mode and altered, 'premature change')
                x.update(diverged=1, first_change_sum=t)
            else:
                r.require(step[:10] == reference[t], 'common actions')
        k = abs(prior)
        eligible = t >= 2 and k > debit and energy+debit-k > 0 and energy+debit+k <= 1023
        r.require(altered in (0, 1) and (not altered or mode and t > mode)
                  and changed in (0, 1) and (not changed or eligible and mode != 1 and width)
                  and (0 <= other <= 6 and (other == a or changed) if eligible else other == -1),
                  'private readout')
        if eligible:
            gain, loss = (a, other) if prior > 0 else (other, a)
            x.update(eligible=1, eligible_bad=int(prior < 0), zero_width=int(not width),
                     private_score=changed, different=int(a != other),
                     gain_only=int(gain == 5 != loss), loss_only=int(loss == 5 != gain))
        x.update(ticks=1, risk=bad, good=int(bite > 0), bad=int(bite < 0), paid=fee,
                 post_meals=int(bool(prior)), post_bad=int(prior < 0), altered=altered,
                 earned=max(0,bite), lost=max(0,-bite), gathers=int(a == 5),
                 attack_attempts=int(a == 6), moves=int(move), travel=int(move)+extra)
        path.append(step[:10])
        energy, health, prior, debit = e, hp, bite, 1+fee
        if not live:
            break
    x.update(alive=live, energy=e, health=hp, living_energy=e*live, net=e-30, gained=int(live and e>30))
    r.require(next(lines).split() == [b'end', *(str(x[k]).encode() for k in END)]
              and (not mode or x['diverged'] or path == reference), 'terminal counters')
    return x, path


def one(exe, parent, cohort, root, tape):
    seed = root['seed']
    folder = parent/cohort/'wide'/seed
    frame = (folder/'entry').read_bytes()
    r.require(sha256(frame).hexdigest() == root['entry_sha256'] and
              r.digest(folder/'entry.prior') == root['entry_prior_sha256'], 'entry mismatch')
    sites, donors = sample(frame, root)
    payload = ' '.join(map(str, sites))+'\n'+''.join(f'{j} {u}\n' for j,u,_ in donors)
    raw = subprocess.check_output([exe, folder/'entry', seed, root['field']],
                                  input=payload.encode(), timeout=240)
    if tape.exists():
        r.require(raw == tape.read_bytes(), 'build drift')
        return []
    tape.write_bytes(raw)
    risk = hazards(root)
    fees = [[fee_draw(int(seed), i+5, t) for t in range(192)] for i in range(4)]
    lines, cases = iter(raw.splitlines()), {}
    for rate in RATES:
        for rank, (j, _, width) in enumerate(donors):
            def trait(locus):
                return abs(unpack_from('<h',frame,249088+2*(512*locus+j))[0])
            for i, site in enumerate(sites):
                r.require(next(lines) == f'case {rate} {rank} {i} {width}'.encode(), 'tape order')
                ref = []
                for code, mode in enumerate(MODES):
                    x, path = trial(lines, rate, code, width, site, fees[i], risk, trait,
                                    frame[21696:22720], ref)
                    if not code:
                        ref = path
                    cases[rate,mode,rank*4+i] = x
    r.require(next(lines, None) is None, 'extra case')
    return reduce_cases(cases, cohort, root)


def reduce_cases(cases, cohort, root):
    rows = []
    for rate in RATES:
        for mode in MODES:
            data = [cases[rate,mode,i] for i in range(64)]
            base = [cases[rate,'latest',i] for i in range(64)]
            totals = {k:sum(x[k] for x in data) for k in COUNTS}
            for label, field in [('alive','alive'), ('living','living_energy')]:
                totals[label+'_up'] = sum(x[field] > b[field] for x,b in zip(data,base))
                totals[label+'_down'] = sum(x[field] < b[field] for x,b in zip(data,base))
            for k in ('alive','gained'):
                totals[k+'_all'] = sum(all(cases[s,mode,i][k] for s in RATES) for i in range(64))
            rows.append(dict(cohort=cohort, seed=root['seed'], rate=rate, mode=mode,
                             hazard_sites=int(root['hazards_high']), trials=64, **totals))
    return rows


def provenance(parents):
    return dict(parents=parents, design=r.digest(r.HERE/'portability.md'),
                native=r.digest(r.HERE/'portability.cpp'), driver=r.digest(Path(__file__)))


def check(folder):
    parents, cases = inputs()
    rec = json.loads((folder/'receipt.json').read_text())
    path = folder/'populations.csv'
    hashes = [rec[m][k] for m in ('main','alt') for k in ('binary','sources')]
    r.require(all(rec[k] == v for k,v in provenance(parents).items()) and
              rec['populations'] == r.digest(path) and rec['main']['tapes'] == rec['alt']['tapes']
              and all(re.fullmatch('[a-f0-9]{64}', h) for h in hashes+[rec['main']['tapes']]),
              'provenance')
    rows = audit.rows(path)
    expected = [(c, root, rate, mode) for c,root in cases for rate in RATES for mode in MODES]
    r.require(len(rows) == len(expected), 'population coverage')
    groups, broad = {}, {}
    for (cohort, root, rate, mode), row in zip(expected, rows):
        seed = root['seed']
        r.require(list(row) == COLS and [row[k] for k in COLS[:6]] ==
                  [cohort, seed, str(rate), mode, root['hazards_high'], '64'], 'assignment')
        x = {k:int(row[k]) for k in COUNTS+PAIRED}
        t, a = x['ticks'], x['alive']
        r.require(all(v>=0 for k,v in x.items() if k not in ('energy','net','health')) and
                  x['gained'] <= a <= 64 and 192*a+64-a <= t <= 64*192 and
                  x['moves']+x['gathers']+x['attack_attempts'] <= t and
                  2*x['moves'] <= x['travel'] <= 6*x['moves'] and max(x['paid'],x['risk']) <= t and
                  x['good']+x['bad'] <= x['gathers'] and
                  x['good'] <= x['earned'] <= 7*x['good'] and x['bad'] <= x['lost'] <= 7*x['bad'] and
                  x['energy']-64*30 == x['net'] == x['earned']-x['lost']-x['gathers']-x['travel']
                  -x['attack_attempts']-x['paid'] and x['living_energy'] >= a+30*x['gained'] and
                  x['living_energy']-x['energy'] <= 9*(64-a), 'aggregate ledger')
        r.require(x['eligible_bad']<=x['post_bad']<=x['bad'] and
                  x['eligible_bad']<=x['eligible']<=x['post_meals']<=x['good']+x['bad'] and
                  x['gain_only']+x['loss_only'] <= x['different'] <= x['private_score']
                  <= x['eligible']-x['zero_width'] and (mode!='latest' or not x['private_score'])
                  and x['diverged'] <= min(64,x['altered']) and x['altered'] <= t
                  and (mode!='intact' or not x['altered']) and
                  (MODES.index(mode)+1)*x['diverged'] <= x['first_change_sum'] <= 191*x['diverged'],
                  'private contrast')
        broad_key = x['alive_all'],x['gained_all']
        r.require(broad.setdefault((seed,mode),broad_key) == broad_key and
                  x['gained_all'] <= min(x['gained'],x['alive_all']) and x['alive_all'] <= a, 'breadth')
        group = groups.setdefault((cohort,seed,rate), {})
        group[mode] = x
        if mode!='intact' and not x['diverged']:
            r.require(all(x[k] == group['intact'][k] for k in END if k!='altered'), 'copy drift')
        if mode=='two':
            for key,y in group.items():
                r.require(y['alive_up']-y['alive_down'] == y['alive']-group['latest']['alive']
                          and y['alive_up'] <= y['living_up'] <= y['alive']
                          and y['alive_down'] <= y['living_down'] <= group['latest']['alive']
                          and y['living_up']+y['living_down'] <= 64
                          and (key!='latest' or not y['living_up']+y['living_down']), 'paired outcomes')
    summary = {}
    for c,n in SIZES.items():
        by_rate = {}
        for rate in RATES:
            g = [y for (cohort,_,s),y in groups.items() if cohort==c and s==rate]
            by_rate[str(rate)] = {m:dict(
                totals={k:sum(y[m][k] for y in g) for k in COUNTS+PAIRED},
                versus_latest={k:audit.contrasts([y[m] for y in g],[y['latest'] for y in g],k)
                               for k in ('alive','living_energy')}) for m in MODES}
        summary[c] = dict(assigned=64, entrants=n, trials_per_cell=n*64, rates=by_rate)
    return summary


def run(parent, work):
    r.require(not work.is_relative_to(r.REPO), 'external directory required')
    parents, cases = inputs()
    rec = provenance(parents)
    work.mkdir(parents=True)
    private, out = work/'private', work/'aggregate'
    private.mkdir(mode=0o700)
    rows = []
    for mode in ('main','alt'):
        with TemporaryDirectory(dir=work) as tmp:
            start = time.monotonic()
            exe = r.build(Path(tmp), mode, 'portability.cpp')
            digest = sha256()
            for i, (cohort, root) in enumerate(cases,1):
                tape = private/root['seed']
                r.require(tape.exists() == (mode=='alt'), 'tape coverage')
                rows.extend(one(exe, parent, cohort, root, tape))
                digest.update(sha256(tape.read_bytes()).digest())
                print(mode,i,len(cases),round(time.monotonic()-start,1),flush=True)
            rec[mode] = dict(binary=r.digest(exe), sources=r.digest(exe.with_suffix('.sources')),
                             tapes=digest.hexdigest())
    out.mkdir()
    r.table(out/'populations.csv',rows)
    rec['populations'] = r.digest(out/'populations.csv')
    r.emit(out/'receipt.json',rec)
    r.emit(out/'summary.json',check(out))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('work',type=Path,nargs='?')
    cli.add_argument('--verify',action='store_true')
    a = cli.parse_args()
    if a.verify:
        r.require(not a.work and check(a.source) == json.loads((a.source/'summary.json').read_text()),
                  'summary drift')
    else:
        if not a.work:
            cli.error('work directory required')
        run(a.source.resolve(),a.work.resolve())
