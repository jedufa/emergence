"""Reproduce the published CPU study or check the receipts without running simulations."""
import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..records import digest, encode, integer, load, require, unseal

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]


def _plan(root, jobs):
    integer(jobs, 1, 8)
    cpus = ('--jobs', str(jobs))
    workers = ('--workers', str(min(2, jobs)))
    return {
        'w32': ('w32', '--catalog'),
        'minimum': ('minimum', str(root / 'w32.json')),
        'census': ('census', '--limit', '20', *cpus),
        'expression': ('expression', '--details', *cpus),
        'reentry': ('reentry',),
        'lost': ('lost',),
        'opportunities': ('opportunities', '--events', *cpus),
        'primary': ('timing', '--panel', 'primary', '--details', *workers),
        'repeat': ('timing', '--panel', 'repeat', '--details', *workers),
        'transplant': ('transplant', '--details'),
        'displacement': ('displacement', '--details'),
        'vanished': ('vanished', '--details', *cpus),
        'fresh': ('fresh', '--details', *cpus),
    }


def _index(names):
    text = (HERE / 'receipts.sha256').read_text(encoding='ascii')
    pairs = [line.split() for line in text.splitlines()]
    require(len(pairs) == len(names) and [key for _, key in pairs] == list(names),
            'incomplete study index')
    return {key: sha for sha, key in pairs}


def _verify(record, kind, expected):
    data = unseal(record, 'retrospect.' + kind)
    require(record['sha256'] == expected and data.get('status', 'COMPLETE') == 'COMPLETE',
            f'{kind} differs from the published study')
    return data


def _write(path, record):
    # Publish a whole record after validation. Never overwrite an existing file.
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            out.write(encode(record) + b'\n')
            out.close()
            os.link(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def _combine(records):
    w32, width = records['w32'], records['minimum']
    require(w32['catalog_sha256'] == width['catalog_sha256'] == digest(w32['catalog']) and
            len(w32['catalog']['cases']) == sum(width['summary']['minima'].values()),
            'different W32 catalog')
    scan, edges = records['census'], records['expression']
    require(scan['edge_sha256'] == edges['edge_sha256'] and
            scan['assigned'] == edges['totals']['assigned'] == 1536 and
            edges['origins_sha256'] == digest(edges['origins']),
            'direct scan and minimized graph counts disagree')
    paired = records['transplant']
    past = records['reentry']
    require(paired['census_sha256'] == past['evidence']['ledger_sha256'], 'different backgrounds')
    for birth, previous in zip(paired['births'], (past['first'], past['first_retained'])):
        require(all(birth[k] == previous[k] for k in ('serial', 'tick', 'slot', 'word', 'rule_id')),
                'mismatched births')
    for panel in ('primary', 'repeat'):
        timing = records[panel]
        require(timing['pairs_sha256'] == digest(timing['pairs']) ==
                records['displacement']['timing_pairs_sha256'][panel],
                'timing and placement disagree')
    lost = records['vanished']
    first = scan['recurrent_lost'][0]
    require(first['representative'] == records['lost']['representative'] == lost['representative']
            and first['origins_with_gains'] == lost['origins'] and
            digest(lost['records']) == lost['records_sha256'], 'lost rule mismatch')
    new = records['fresh']
    require(digest(new['pairs']) == new['pairs_sha256'] and
            new['eligible'] + new['no_gain'] + new['unavailable_background'] == new['assigned'],
            'fresh denominators disagree')
    opportunities = records['opportunities']
    require(opportunities['full_archive_matched'] and opportunities['paired_origins'] == 512,
            'missing eight-row history')
    return dict(widths=width['summary']['minima'], four_row_origins=scan['assigned'],
                decisions=scan['totals']['decisions'], gains=scan['totals']['gains'],
                first_loss_then_return=scan['totals']['novel_first_zero_at_cutoff'],
                eight_row_gains=opportunities['totals']['gains'],
                lost_rule_origins=lost['origins'], new_pairs=new['assigned'],
                new_eligible=new['eligible'], new_effect=new['follow_4096']['combined']['edited_minus_parent'])


def build(directory, jobs=1, *, check=False, resume=False):
    from . import configure, run
    root = Path(directory).resolve()
    require(not root.is_relative_to(REPO), 'use a directory outside the source checkout')
    require(not (check and resume), 'choose one mode')
    plan = _plan(root, jobs)
    expected = _index(plan)
    if not check:
        root.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    configure(parser)
    outputs = {}
    for key, command in plan.items():
        path = root / (key + '.json')
        require(not path.is_symlink() and (not path.exists() or path.is_file()),
                f'expected regular file for {key}')
        exists = path.exists()
        if check or exists:
            require(exists, f'missing {key} receipt')
            outputs[key] = _verify(load(path), command[0], expected[key])
            if check or resume:
                continue
        result = run(parser.parse_args(command))
        outputs[key] = _verify(result, command[0], expected[key])
        if not exists:
            _write(path, result)
    return dict(status='COMPLETE', receipts=expected, summary=_combine(outputs))
