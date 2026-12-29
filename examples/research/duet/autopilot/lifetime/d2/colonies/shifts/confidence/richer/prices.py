"""Infinite-life payment rates per signed offer including the expected pause bill."""
import json
from .. import controls, report


def gross(t, switch, error):
    # All comparators in this calculation rest through and ignore blanks.
    mass = {(0,0):.5, (0,2):.5}
    for _ in range(500):
        nxt = {}
        wins = losses = 0.
        for (u,s),prob in mass.items():
            assert t[u][1][0:2] == (0,u)
            for sign in (0,2):
                q = prob*(switch if sign != s else 1-switch)/2
                for k in (0,2):
                    take, lo, hi = t[u][k]
                    rise = take*(error if sign != k else 1-error)
                    wins += q*rise
                    losses += q*(take-rise)
                    for to,p in ((lo,1-rise),(hi,rise)):
                        nxt[to,sign] = nxt.get((to,sign),0.)+q*p
        if sum(abs(v-mass.get(k,0)) for k,v in nxt.items()) < 1e-14:
            break
        mass = nxt
    else:
        raise ValueError('stationary mass did not converge')
    return wins, losses


def prices():
    out = {}
    regimes = [(121/512,0),(1/32,1/8),(1/32,0)]
    for arm, pars in zip(report.ARMS,regimes,strict=True):
        out[arm] = {}
        for name,t in controls.alternatives():
            if name.endswith('_1') and not name.endswith('_-1'):
                continue
            w,l = gross(t,*pars)
            out[arm][name] = {str(price):round((price+1)*w-9*l-1-.6,7)
                              for price in range(6,11)}
    return out


if __name__ == '__main__':
    print(json.dumps(prices(),indent=2,sort_keys=True))
