"""Generate the three prespecified cuts and the six distinct contrasts per cut."""
import json
from pathlib import Path
from .. import verify as v
from ..lineage import timing as t

HERE = Path(__file__).resolve().parent
SIZES = (1024, 4096, 6144)
PAIRS = (('B','C'), ('C','F'), ('F','B'), ('B','LB'), ('C','LC'), ('F','LF'))
SOURCE = '358dbb2b2aafacd3c92219bb04abb05d7e58b73a'


def plans():
    original = v.read(HERE.parent/'transfer/plans/half_lc.json')
    result = {}
    for size in SIZES:
        for i, j in PAIRS:
            arms = [dict(arm_id=t.a.label(t.RULES[k]), mode=t.RULES[k][0],
                         law=t.RULES[k][1], intervention=t.RULES[k][2]) for k in (i,j)]
            allowance = {1024:240, 4096:540, 6144:720}[size]
            plan = dict(original, founders=size, arms=arms, control_arm=arms[0]['arm_id'],
                        question='Does an older private balance buy time even when both populations die?',
                        hypothesis='Intact reading order prolongs challenge duration across growth modes.',
                        alternative='The benefit concentrates in a few origins that survive to the cap.',
                        prediction='Intact duration is longer in each main block and one joint failure lower bound is positive.',
                        falsifier='A nonpositive total rejects the first prediction. Nonpositive upper bounds everywhere reject the second.',
                        budget=dict(original['budget'], max_gpu_seconds=allowance,
                                    max_elapsed_seconds=allowance+180))
            v.check_plan(plan)
            result[f'p{size}_{i.lower()}_{j.lower()}'] = plan
    return result


if __name__ == '__main__':
    expected = plans()
    for name, plan in expected.items():
        p = HERE/'plans'/(name+'.json')
        if not p.exists():
            with p.open('x') as out:
                out.write(json.dumps(plan, indent=2)+'\n')
        v.require(v.read(p) == plan, 'assignment drift')
    print(len(expected), 'frozen panels')
