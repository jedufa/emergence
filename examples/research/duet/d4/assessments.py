"""Small, read-only feedback and pressure reports for Assist."""
from pathlib import Path
from tempfile import TemporaryDirectory

from . import focal, gradient, parents, run as r, second_panel, transfer288
from .expansion import archive


def checked(folder, value):
    r.require(r.assist.load(folder/'audit.json')==value,'stored assessment drift in '+folder.name)
    return value


def feedback(root, data, full):
    direct=checked(data/'focal',focal.check(root,data/'focal'))
    isolated=checked(data/'second_panel',second_panel.verify(root,data/'second_panel'))
    births=checked(data/'parents',parents.verify(root,data/'parents',data/'second_panel'))
    r.require(isolated['entrants']==births['entrants'] and isolated['assigned']==births['assigned']==1024,
              'unmatched follow-up')
    contrasts=isolated['contrasts']['living']
    out=dict(ok=True,study='d4-feedback',assigned=births['assigned'],entrants=births['entrants'],
             subjects=births['subjects'],living_energy={k:contrasts[k] for k in ('grouped','difference')},
             direct_births=births['contrasts'],
             selected_intact_minus_silent_births={p:x['silent_row']['intact_minus_births']
                                                  for p,x in direct.items()},
             scope='Intact minus latest, per entrant. Selected row tests are separate. No learning endpoint.')
    if full:
        out['detail']=dict(selected=direct,isolated=isolated,community=births)
    return out


def pressure(root, data, full):
    base=data/'gradient'
    panels={}
    for name in ('calibration','check'):
        path=base/name
        panels[name]=checked(path,gradient.check(root,path,name,panels.get('calibration')))
    folder=data/'transfer288'
    histories=checked(folder,transfer288.check(root,folder,base))
    def counts(x):
        level=x['levels'][str(x['selected'])]
        return dict(assigned=x['assigned'],entrants=x['entrants'],intact=level['intact']['alive'],
                    latest=level['latest']['alive'],intact_minus_latest=level['intact_minus_latest'])
    out=dict(ok=True,study='d4-pressure',risk_per_1024=panels['calibration']['selected'],
             panels={k:counts(v) for k,v in panels.items()},
             permuted_minus_ordered=histories['primary'],
             scope='Joint occupancy at both speeds in the check panel. The calibration panel set the risk.')
    if full:
        out['detail']=dict(panels=panels,histories=histories)
    return out


def evidence(study, full):
    if study=='expansion':
        return archive.evidence(full)
    data=r.HERE/'data'
    with TemporaryDirectory() as name:
        root=Path(name)
        archive.materialize(data/'expansion',root)
        return {'feedback':feedback,'pressure':pressure}[study](root,data,full)
