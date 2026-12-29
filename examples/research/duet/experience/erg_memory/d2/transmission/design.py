"""Generate the six pairs used to compare inheritance with reading order."""
from pathlib import Path
import json
from .. import design as base

HERE=Path(__file__).resolve().parent
SOURCE=base.SOURCE


def plans():
    original=base.plans()
    result={}
    for size in (4096,6144):
        for code in 'CBF':
            key=code.lower()
            ref=original[f'p{size}_{key}_l{key}']
            rule=base.t.RULES['X'+code]
            pair=[ref['arms'][0],dict(arm_id=base.t.a.label(rule),mode=rule[0],
                                      law=rule[1],intervention=rule[2])]
            plan=dict(ref, arms=pair, control_arm=pair[0]['arm_id'],
                      question='How does row exchange at birth compare with changing an older reading?',
                      hypothesis='Reading order dominates net duration while exchange can move in either direction.',
                      alternative='A large net transmission effect is hidden in a smaller group.',
                      prediction='In every quarter and growth mode the reading contrast exceeds five absolute exchange contrasts.',
                      falsifier='Any cell at or below five times the absolute exchange difference defeats the prediction.')
            base.v.check_plan(plan)
            result[f'x{size}_{key}']=plan
    return result


if __name__=='__main__':
    for name,p in plans().items():
        target=HERE/'plans'/(name+'.json')
        if not target.exists():
            target.write_text(json.dumps(p,indent=2)+'\n')
        base.v.require(p==base.v.read(target),'assignment change')
