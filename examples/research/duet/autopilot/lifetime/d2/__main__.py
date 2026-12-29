"""Read checked D2 comparisons. Never submit work or replay a simulation."""
import argparse
import json
from pathlib import Path

from .report import evidence as e


def render(data):
    source = (e.HERE / 'reader.html').read_text()
    marker = '__D2_EVIDENCE__'
    if source.count(marker) != 1:
        raise ValueError('missing or duplicated data marker')
    raw = json.dumps(data, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    return source.replace(marker, raw)


def brief(data):
    a, pause, noisy = data['archive'], data['pause'], data['noise']
    print(f"Archive   {a['people_changed']}/{a['exposed']} changed actions, "
          f"{a['better']} better and {a['worse']} worse in {a['contexts']} switched comparisons")
    for arm in ('full', 'reset'):
        v = pause[arm]
        print(f"Pause     {arm} {v['post_correct']}/{v['post_reached']} reached, "
              f"{v['post_missed']} missed, {v['net']:+d} net")
    for key in ('eight', 'four_pairs'):
        one, two = noisy['expectation'][key]
        print(f"Noise     {key} K2 minus K1 {two-one:+.3f} net per life")
    d = data['gpu']
    if d:
        u = d['usage']
        print(f"ERG       {u['panels']} panels, {u['assignments']} assignments, "
              f"predictions {', '.join(d['predictions'])}")
        if 'pilot' in d:
            print(f"Pilot     One extra panel, fresh-sign lower bound beyond pilot {d['pilot']['lower']:+d} ticks")
    else:
        print("ERG       aggregate pending")
    print("Scope     No demonstration of naturally evolved lifetime learning.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group()
    args.add_argument('--json', action='store_true', help='print compact evidence')
    args.add_argument('--html', type=Path, help='create a new offline report outside the checkout')
    flags = parser.parse_args()
    data = e.report()
    if flags.json:
        print(json.dumps(data, separators=(',', ':')))
    elif flags.html:
        path = flags.html.resolve()
        if path.suffix != '.html' or path.is_relative_to(e.ROOT.parents[5]):
            parser.error('choose a new .html file outside the checkout')
        with path.open('x', encoding='utf-8') as stream:
            stream.write(render(data))
    else:
        brief(data)


if __name__ == '__main__':
    main()
