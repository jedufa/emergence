"""Independent integer W32 site, policy, combat and life-history model.

No native imports, RNG sharing or recorded expected grids. Force an integer
resource multiplier and zero growth/capacity variation to make site evolution
deterministic. Birth, delayed hazards and Jungle are off in this comparison.
"""
from __future__ import annotations

import random
import subprocess
from pathlib import Path

import pytest


def _adjacent(site, direction):
    y, x = divmod(site, 32)
    dx, dy = [(0, 0), (0, -1), (1, 0), (0, 1), (-1, 0)][direction]
    return (y + dy) % 32 * 32 + (x + dx) % 32


def _policy(condition, site, neighbors, genome):
    energy, health, age = condition
    terrain, food, waste, scent, pending, impact = site
    inputs = [32, energy // 8 - 16, health // 4 - 16, food // 4 - 16, -16, -16,
              impact // 4 - 16, pending // 4 - 16, scent // 4 - 16, waste // 4 - 16,
              age // 8 - 16, *neighbors, food - impact - 8 * terrain]
    values = [max(-127, min(127, v)) for v in inputs]
    scores = [sum(v * w for v, w in zip(values, genome[a:112:7], strict=True)) for a in range(7)]
    return scores.index(max(scores))


def _updates(sites, agents, genes, ticks, growth, multiplier, movement, uptake):
    occupied = {a[1]: i for i, a in enumerate(agents)}
    for tick in range(ticks):
        for site in sites:
            terrain, food, waste, scent, pending, impact = site
            waste, scent = max(0, waste - 1), max(0, scent - 1)
            impact = min(4095, impact + pending)
            if impact:
                food = max(0, food - max(1, impact // 32))
                impact -= 1
            ceiling = multiplier * (96 - 8 * terrain)
            increment = max(0, multiplier * (growth + (terrain == 0)) - waste // 32)
            site[1:] = [min(ceiling, food + increment), waste, scent, 0, impact]
        actions = [-1] * len(agents)
        bids = {}
        for pos, index in occupied.items():
            neighbors = [-16 if _adjacent(pos, d) in occupied else 16 for d in range(1, 5)]
            action = _policy(agents[index][2:], sites[pos], neighbors, genes[index])
            actions[index] = action
            if 1 <= action <= 4 and (target := _adjacent(pos, action)) not in occupied:
                bids.setdefault(target, []).append(index)
        for target, candidates in bids.items():
            winner = min(candidates, key=lambda i: agents[i][0])
            del occupied[agents[winner][1]]
            agents[winner][1] = target
            occupied[target] = winner
        for pos, i in occupied.items():
            east = _adjacent(pos, 2)
            if actions[i] == 6 and east in occupied:
                agents[occupied[east]][3] -= 3
        deaths = 0
        for pos, i in list(occupied.items()):
            agent, site, genome = agents[i], sites[pos], genes[i]
            action = actions[i]
            agent[4] += 1
            site[3] = min(4095, site[3] + 2)
            site[2] = min(4095, site[2] + 1)
            if action != 0:
                agent[2] -= 1
            if 1 <= action <= 4:
                agent[2] -= movement + site[0] + abs(genome[113]) % 2
            if action == 5 and agent[3] > 0:
                amount = min(site[1], uptake + abs(genome[114]) % 4)
                agent[2] += amount
                site[1] -= amount
                site[2] = min(4095, site[2] + amount)
                site[4] = min(4095, amount)
            agent[2] = min(32767, max(-32767, agent[2]))
            if min(agent[2], agent[3]) <= 0 or agent[4] > 384 + abs(genome[118]) % 128:
                del occupied[pos]
                deaths += 1
        yield [tick + 1, len(occupied), deaths]
        for i, agent in enumerate(agents):
            yield [actions[i], *agent[1:], int(occupied.get(agent[1]) == i)]
        for pos, site in enumerate(sites):
            yield [occupied.get(pos, -1), *site[1:]]


@pytest.fixture(scope="module")
def adapter(tmp_path_factory):
    exe = tmp_path_factory.mktemp("w32-io") / "observer"
    source = Path(__file__).with_name("w32_observer_rev2.cpp")
    subprocess.run(["c++", "-std=c++20", "-O1", str(source), "-o", str(exe)], check=True)
    return exe


@pytest.mark.parametrize("seed", range(6))
def test_independent_w32_trajectories(adapter, seed):
    rng = random.Random(seed)
    sites = [[rng.randrange(4), rng.randrange(200), rng.randrange(128), rng.randrange(128),
              rng.randrange(32), rng.randrange(256)] for _ in range(1024)]
    # Include edge wrapping, a contested empty cell, an occupied destination,
    # an attacked gatherer, energy exhaustion and age death in the first tick.
    positions = [0, 2, 31, 32, 33, 65, 64, 900] + rng.sample(range(100, 890), 32)
    agents = [[501-i, pos, rng.randrange(3, 70), rng.randrange(1, 31), rng.randrange(410)]
              for i, pos in enumerate(positions)]
    agents[0][2:], agents[4][3], agents[5][2], agents[7][4] = [40, 20, 1], 2, 1, 550
    settings = 12, seed % 4, seed % 3, seed + 1, seed + 3
    ticks, growth, multiplier, movement, uptake = settings
    rows = [[len(agents), ticks, growth, multiplier * 65536, movement, uptake], *sites]
    genes = []
    for i, agent in enumerate(agents):
        alleles = [[rng.randint(-5, 5) for _ in range(128)] for _ in range(2)]
        if i < 8:
            for half in alleles:
                half[:112] = [0] * 112
                half[[2, 4, 2, 6, 5, 3, 4, 0][i]] = 10
        rows.extend([agent, *alleles])
        genes.append([int((x + y) / 2) for x, y in zip(*alleles)])
    data = "\n".join(" ".join(map(str, row)) for row in rows) + "\n"
    actual = subprocess.check_output([adapter], input=data, text=True).splitlines()
    model = _updates(sites, agents, genes, *settings)
    for i, (line, expected) in enumerate(zip(actual, model, strict=True)):
        assert list(map(int, line.split())) == expected, divmod(i, 1 + len(agents) + len(sites))
