"""Classify a table by local behavior alone, before consulting its return."""
from itertools import product

BLANK = {'keep': (-1,1), 'toggle': (1,-1), 'force_minus': (-1,-1), 'force_plus': (1,1)}
GROUPS = tuple(product((1,-1), BLANK))


def identify(action, transition):
    """Return (initially preferred cue sign, blank update on h) or None."""
    initial = 1 if action & 4 else -1
    blank = []
    for h in (-1,1):
        preferred = -initial*h
        for x in (-1,0,1):
            cell = 3*int(h>0)+1+x
            take = (action >> cell) & 1
            if take != (x==preferred):
                return None
            # A rest cannot gain. A nonblank gather can either lose or gain.
            for gain in range(1+take):
                after = 1 if transition & (1 << (2*cell+gain)) else -1
                if x==0:
                    blank.append(after)
                elif after != (-h if take and not gain else h):
                    return None
    return initial, next(k for k,v in BLANK.items() if v==tuple(blank))
