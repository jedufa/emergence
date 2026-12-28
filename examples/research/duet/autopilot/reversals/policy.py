"""Selection, assignments and classification for the duration-order check."""
from collections import Counter
from itertools import combinations

GRID = (256, 320, 384, 448, 512)
ORDERS = ("reversal", "short_only", "both_survive", "both_die")
CONTROLS = ("matched", "intact_failure", "sustained_survival", "sustained_only")


def fields(index):
    first = 3260000047 + 79031 * 8 * index
    result = [first + 79031*i for i in range(8)]
    if type(index) is not int or index < 0 or result[-1] >= 2**32:
        raise ValueError("Invalid field block")
    return result


def select(grids):
    """Use only the original five outcomes per seed. Return all candidates and the capped set."""
    candidates = []
    for origin, grid in sorted(grids.items()):
        if sorted(grid) != list(GRID) or not all(type(v) is int and 0 <= v <= 512 for v in grid.values()):
            raise ValueError("Expected five final living counts per original history")
        pairs = [(b-a, a, b) for a,b in combinations(GRID,2) if not grid[a] and grid[b]]
        if pairs:
            _, a, b = min(pairs)
            candidates.append(dict(origin=origin, short=a, long=b, original_short_end=grid[a],
                                   original_long_end=grid[b], possible_pairs=len(pairs)))
    return candidates, candidates[:3]


def classify(intact, sustained, short_end, long_end):
    control = { (True,False):"matched", (False,False):"intact_failure",
                (True,True):"sustained_survival", (False,True):"sustained_only" }
    direction = { (False,True):"reversal", (True,False):"short_only",
                  (True,True):"both_survive", (False,False):"both_die" }
    return control[bool(intact),bool(sustained)], direction[bool(short_end),bool(long_end)]


def summarize(rows):
    def group(group_rows):
        counts = Counter(r["order"] for r in group_rows)
        return dict(n=len(group_rows), **{k:counts[k] for k in ORDERS},
                    ties=counts["both_survive"]+counts["both_die"])
    strata = {name:group([r for r in rows if r["control"]==name]) for name in CONTROLS}
    matched = strata["matched"]
    return dict(all=group(rows), by_control=strata,
                matched_reversal_rate=(f"{matched['reversal']}/{matched['n']}" if matched["n"] else None),
                intact_failures=sum(not r["intact"] for r in rows),
                sustained_survivals=sum(bool(r["sustained"]) for r in rows),
                challenge_world_ticks=sum(r["ticks"] for r in rows),
                challenge_agent_decisions=sum(r["decisions"] for r in rows))
