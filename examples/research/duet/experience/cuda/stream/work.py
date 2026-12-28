"""Estimate dispatch work from a fixed historical panel. No simulations or GPU calls."""
import csv
from pathlib import Path
from math import ceil
import json

HERE = Path(__file__).resolve().parent
MIB = 1 << 20
K = 32


def blocks(ticks, horizon):
    if not ticks:
        return 0
    cut = 1024
    while cut < ticks:
        cut *= 2
    return ceil(min(horizon, cut)/K)


def size(n, roots, origins, budget_mib, weather):
    """Match fit() for the complete batch with the given explicit budget free."""
    allowed = budget_mib*MIB
    lane = 502300 + 8*weather
    packet = 2048*K*weather
    slots = min(n+roots, max(allowed//(lane+packet), (allowed-origins*packet)//lane))
    cap = min(slots-1, slots-slots//4)
    if cap < 1:
        raise ValueError("the budget cannot hold two lanes")
    extra = slots*8*weather + min(slots, origins)*packet
    return dict(slots=slots, max_roots=cap, root_waves=ceil(roots/cap),
                pool_mib=round((slots*502300+extra)/MIB,2), weather_bytes=extra)


def packets(panel, stages):
    """Count generated seed-ticks, including retired tails until the next cut."""
    def phase(items, horizon):
        # The longest surviving member determines how long its seed needs draws.
        groups = {}
        for seed, length in items:
            groups[seed] = max(groups.get(seed, 0), blocks(length,horizon))
        return K*sum(groups.values())

    roots = len(panel)
    pool = size(roots*len(stages),roots,len({r["seed"] for r in panel}),768,True)
    wave = pool["max_roots"]
    dev = live = 0
    for start in range(0,roots,wave):
        rows = panel[start:start+wave]
        dev += phase([(r["seed"],int(r["ticks"])) for r in rows],57600)
        # Reproduce the disjoint low/high swaps at every development cut.
        width = len(rows)
        for end in (1024,2048,4096,8192,16384,32768,57600):
            def survives(r):
                return int(r["ticks"])>end or int(r["active"])>0
            keep = sum(survives(r) for r in rows[:width])
            high = keep
            for low in range(keep):
                if not survives(rows[low]):
                    while not survives(rows[high]):
                        high += 1
                    rows[low], rows[high] = rows[high], rows[low]
                    high += 1
            width = keep
        requests = [(r["seed"],int(r[k])) for r in rows[:width] for k in stages]
        room = pool["slots"]-width
        while requests:
            take = ceil(len(requests)/ceil(len(requests)/room))
            live += phase(requests[:take],14400)
            requests = requests[take:]
    return dict(development_seed_ticks=dev,challenge_seed_ticks=live,
                site_rng_calls=1024*(dev+live), **pool)


def project():
    with (HERE.parents[1] / "duplication/data/panel.csv").open(newline="") as stream:
        panel = list(csv.DictReader(stream))
    stages = ("normal_ticks", "third_ticks", "remove_ticks")
    roots = len(panel)
    outcomes = len(stages)*roots
    alive = sum(int(r["active"]) > 0 for r in panel)
    dev = sum(int(r["ticks"]) for r in panel)
    challenges = sum(int(r[key]) for r in panel for key in stages)
    dev_blocks = sum(blocks(int(r["ticks"]), 57600) for r in panel)
    live_blocks = sum(blocks(int(r[key]), 14400) for r in panel for key in stages)
    # The earlier panel has three follow-ups for each mode, not the
    # later 3+5+5 design. Use exactly the old recorded lengths.
    stream = dict(transitions=dev+challenges, grid_blocks=dev_blocks+live_blocks,
                  final_rows_read=roots-alive+3*alive)
    sprint = dict(transitions=dev+challenges, grid_blocks=(57600*roots+14400*outcomes)//K,
                  final_rows_read=outcomes)
    baseline = dict(transitions=3*dev+challenges, grid_blocks=72000*outcomes//K,
                    final_rows_read=outcomes)
    return dict(roots=roots,live_at_fork=alive,outputs=outcomes,baseline=baseline,
                sprint=sprint,stream=stream,weather=packets(panel,stages))


def sizing(n, budget=768):
    # The 13-condition launch order is 3 + 5 + 5, possibly ending mid-group.
    q, r = divmod(n, 13)
    roots = 3*q + (r>0) + (r>3) + (r>8)
    return dict(cases=n, unique=roots, baseline_mib=round(n*502068/MIB,2),
                stream=size(n,roots,ceil(n/13),budget,False),
                weather=size(n,roots,ceil(n/13),budget,True))


if __name__ == "__main__":
    print(json.dumps(dict(historical=project(),
         sizing=[sizing(n) for n in (520, 4975, 8192)]), indent=2))
