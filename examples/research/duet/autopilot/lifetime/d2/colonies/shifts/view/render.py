"""Render a self-contained, read-only view of the archived evidence."""
from argparse import ArgumentParser
import json
from pathlib import Path
from .counter import example

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE.parent/name).read_text())


def payload():
    wild=read('wild/replay.json')['first_by_pool_id']
    groups=read('confirmation/results.json')['groups']
    lived=read('wild/results.json')['all']
    births=read('fork/results.json')['arms']
    study=[births[k]['rates']['1']['births'] for k in ('1','2')]
    return dict(counter=example(),kept=[r['intact'] for r in study],old=[r['old'] for r in study],wild=wild,native=read('native/timeline.json'),
                count=lived['n'],repeated=lived['pools']['both'],
                cells=lived['totals']['both'],
                draws=[len(groups[f'{q}_1_65536']['exact']) for q in (0,1,8)])


def render(data):
    text=(HERE/'story.html').read_text()
    raw=json.dumps(data,ensure_ascii=True,separators=(',',':')).replace('<',r'\u003c')
    if text.count('/*EVIDENCE*/null')!=1:
        raise ValueError('missing data slot')
    return text.replace('/*EVIDENCE*/null',raw)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.parse_args().output.write_text(render(payload()))
