"""One arm substitution suffices to isolate the pilot work difference."""
import json
from pathlib import Path
from ..design import SOURCE, v, t

HERE = Path(__file__).parent
NAME = 'pilot_fresh_lag'


def plans():
    obj = v.read(HERE.parents[1] / 'plans/intersection.json')
    v.require(tuple(v.check_plan(obj).values()) == tuple(t.RULES[k] for k in
              ('B', 'XB', 'LB', 'C', 'XF', 'F')), 'unexpected pilot order')
    v.require(obj['founders'] == 38, 'wrong cut')
    obj['arms'][-1] = dict(arm_id=t.a.label(t.RULES['LF']), mode=2, law=0, intervention=4)
    obj.update(question='How much fresh-sign duration comes from the 38 pilots?',
               hypothesis='The first 792 fresh-sign failure margin extends beyond the pilot.',
               alternative='The split leaves the sign of the remaining joint failures open.',
               prediction='The lower bound excluding pilots stays positive.',
               falsifier='A nonpositive lower bound in the next 754 assignments rejects the prediction.')
    v.check_plan(obj)
    return {NAME: obj}


if __name__ == '__main__':
    plan = plans()[NAME]
    path = HERE / 'plans' / (NAME + '.json')
    if not path.exists():
        with path.open('x') as out:
            out.write(json.dumps(plan, indent=2) + '\n')
    v.require(v.read(path) == plan, 'assignment drift')
