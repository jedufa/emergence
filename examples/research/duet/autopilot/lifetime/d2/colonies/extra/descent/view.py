"""Render a self-contained, read-only view of the observed 82 ticks."""
from pathlib import Path
import json
from . import audit as a


def records():
    data=json.loads((a.HERE/'ancestry.json').read_bytes())
    a.check(a.observe(data['life'],data['born'])==data['observed'],'invalid history')
    retained=None
    rows=[]
    for tick,cue,good,energy,state,eat,delta in data['life']:
        if not cue and retained is None:
            retained=state
        shadow=None
        if cue and retained is not None:
            shadow=a.read(a.GENOME,retained,cue,cue==good)[0]
            retained=None
        rows.append([tick,cue,good if cue else 0,energy,state,eat,delta,shadow])
    return rows


def render():
    template=(a.HERE/'view.html').read_text()
    a.check(template.count('D2_DATA_HERE')==1,'template')
    return template.replace('D2_DATA_HERE',json.dumps(records(),separators=(',',':')))


if __name__=='__main__':
    import sys
    with Path(sys.argv[1]).open('x',encoding='utf-8') as out:
        out.write(render())
