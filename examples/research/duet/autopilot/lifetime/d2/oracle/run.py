"""Reproduce the geometric-hazard transfer benchmark from the frozen selection."""
from fractions import Fraction
import json
from pathlib import Path

from .benchmark import bounds, machine, require
from .supplement import compressed

HERE = Path(__file__).resolve().parent
HAZARDS = (8,32,128)
TURNS = 96


def selected():
    rules = json.loads((HERE.parent/'confidence'/'selected.json').read_text())
    require(set(rules)=={'k1','k2','k3'} and
            all(len(rules[f'k{k}'])==2*k for k in (1,2,3)), 'frozen machines')
    return rules


def decimal(x, up):
    """Directed rounding outward to 1e-9, including negative values."""
    scaled = x*10**9
    units = -((-scaled.numerator)//scaled.denominator) if up else scaled.numerator//scaled.denominator
    whole, rem = divmod(abs(units),10**9)
    return ('-' if units<0 else '')+f'{whole}.{rem:09d}'


def interval(lo,hi):
    require(lo<=hi, 'inverted bounds')
    return [decimal(lo,False),decimal(hi,True)]


def dyadic(x):
    power = x.denominator.bit_length()-1
    require(2**power==x.denominator, 'dyadic return')
    return dict(numerator=str(x.numerator), denominator_exponent=power)


def compare(rules,d):
    values = {k:machine(table,d,TURNS) for k,table in rules.items()}
    depth,pairs,lo,hi = bounds(d,TURNS)
    grid_lo,grid_hi = (compressed(d,direction,TURNS) for direction in (False,True))
    require(grid_lo<=grid_hi and max(values.values())<=hi, 'posterior or machine check')
    lower = max(lo,grid_lo,*values.values())
    upper = min(hi,grid_hi)
    if d==8:
        require(rules['k1']==[-1,1], 'fast-hazard rule')
        exact = Fraction(-2421,50)+Fraction(81,50)*Fraction(3,8)**TURNS
        require(lower==exact==upper==values['k1'], 'fast-hazard closed form')
    rows = {k:dict(exact=dyadic(x), net=interval(x,x),
                   gap=interval(lower-x,upper-x)) for k,x in values.items()}
    return dict(suffix_depth=depth, unresolved_pairs=pairs, planned=interval(lo,hi),
                supplemental_grid=interval(grid_lo,grid_hi),
                combined=interval(lower,upper), machines=rows)


def report():
    rules = selected()
    return dict(turns=TURNS, tables=rules,
                hazards={f'1/{d}':compare(rules,d) for d in HAZARDS})


if __name__ == '__main__':
    data = report()
    require(data==json.loads((HERE/'results.json').read_text()), 'posterior replay drift')
    for hazard,entry in data['hazards'].items():
        print(hazard,entry['combined'],{k:v['net'] for k,v in entry['machines'].items()})
