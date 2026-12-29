"""Generate two matched sums for each predeclared prefix."""
import json
from pathlib import Path
from .. import design as base
from ... import verify as v

HERE = Path(__file__).resolve().parent
SOURCE = base.SOURCE
CUTS = (128, 384, 640)


def plans():
    original = base.plans()
    first = original['p1024_b_lb']['arms'][0]
    result = {}
    for size in CUTS:
        ref = original['p1024_f_lf']
        for name, arm in zip(('intact', 'replace'), ref['arms'], strict=True):
            plan = dict(ref, founders=size, arms=[first, arm], control_arm=first['arm_id'],
                        question='Is the fresh-sign duration gain among joint failures spread across the schedule?',
                        hypothesis='The ordinary third reading helps more than one disjoint group.',
                        alternative='All measurable benefit among joint failures is confined to one group.',
                        prediction='Two positive lower bounds or more, and positive overall duration in each group.',
                        falsifier='Fewer than two positive lower bounds or any nonpositive total defeats the respective prediction.')
            v.check_plan(plan)
            result[f'part{size}_{name}'] = plan
    return result


if __name__ == '__main__':
    for name, spec in plans().items():
        path = HERE/'plans'/(name+'.json')
        if not path.exists():
            with path.open('x') as out:
                out.write(json.dumps(spec, indent=2)+'\n')
        v.require(spec == v.read(path), 'plan drift')
