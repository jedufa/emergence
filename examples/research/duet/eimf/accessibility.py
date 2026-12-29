"""Bounded access to one conditional choice, separate from ecological success."""
from collections import Counter, deque
from hashlib import sha256
from itertools import product
import json

from ..autopilot.lifetime.access import oracle
from ..autopilot.lifetime.needs import run as needs
from .records import digest, require

ENTRY_SHA = "d9e419449e257001c236e4d953307414756244e757eeb3be2de40529ed0e1b0f"
CUES = (-16, 0, 16)
STOCKS = ("32", "abundant")
# Both histories end at 50. The signed second intake is +6 or -6, activity
# costs one and no upkeep is applied. These are isolated input sequences.
READINGS = ((45, 50), (57, 50))
GOAL = ((0, 5, 5), (0, 0, 5))
ZERO = (0, 0, 0)


def _classify(winners):
    return dict(correct=sum(x == y for row, target in zip(winners, GOAL, strict=True)
                            for x, y in zip(row, target, strict=True)),
                switches=winners[0][1] != winners[1][1],
                solves=winners == GOAL)


def _constructed(genome):
    # Three mutable alleles in one row on the first strand. The other
    # strand and all other recurrent coefficients are zero.
    sense, loop, motor = genome
    genes = [0] * 10
    genes[0], genes[9], genes[7] = sense, loop, motor
    states, winners = [], []
    for readings in READINGS:
        state = [0]
        for x in readings:
            state = needs.e.next_hidden(genes, state, x)
        states.append(state[0])
        offset = 96 * motor * needs.e.sign(state[0])
        winners.append(tuple(oracle.native.winner([0, -32, -32, -32, -32, 7*x+offset, -32])
                             for x in CUES))
    return dict(alleles=genome, states=states, winners=winners, **_classify(tuple(winners)))


def _landscape():
    # Exhaustive direct optimization and shortest legal point paths use
    # the identical phenotype, objective and bounded three-locus domain.
    grid = {g: _constructed(g) for g in product(range(-3, 4), repeat=3)}
    optimal = max(x["correct"] for x in grid.values())
    start = ZERO
    queue = deque([start])
    cost = {start: 0}
    paths = Counter({start: 1})
    previous = {}
    while queue:
        g = queue.popleft()
        for i, step in product(range(3), (-1, 1)):
            child = g[:i] + (g[i]+step,) + g[i+1:]
            if child not in grid:
                continue
            if child not in cost:
                previous[child] = g
                cost[child] = cost[g] + 1
                queue.append(child)
            if cost[child] == cost[g]+1:
                paths[child] += paths[g]
    solutions = [g for g in grid if grid[g]["solves"]]
    require(len(cost) == len(grid) and solutions, "disconnected allele grid or missing construction")
    length = min(cost[g] for g in solutions)
    nearest = [g for g in solutions if cost[g] == length]
    path = [nearest[0]]
    while path[-1] != start:
        path.append(previous[path[-1]])
    return dict(domain="one row, three alleles, fixed actions and basal scores",
                combinations=len(grid), optimal_choices=optimal, solutions=len(solutions),
                minimum_edits=length, shortest_paths=sum(paths[g] for g in nearest),
                precursor_path=[grid[g] for g in reversed(path)],
                best_by_distance=[max(grid[g]["correct"] for g in grid if cost[g] == d)
                                  for d in range(max(cost.values())+1)],
                landscape_sha256=digest(list(grid.values())))


def _bases(person, first):
    result = {}
    for stock in STOCKS:
        f = first[stock]["features"].copy()
        f[1] = needs.e.clip(person["energy"]//8-16)
        result[stock] = []
        for cue in CUES:
            f[8] = cue
            result[stock].append(needs.dot(person["policy"], f, [0]*7))
    return result


def _winners(strands, bases, readings):
    width = oracle.p.OFFSETS.index(max(map(len, strands)))
    genes = [sum(s[i] for s in strands if i < len(s)) for i in range(oracle.p.OFFSETS[width])]
    result = {stock: [] for stock in bases}
    for sequence in readings:
        h = [0] * width
        for x in sequence:
            h = needs.e.next_hidden(genes, h, x)
        private = [96 * sum(needs.e.sign(x)*genes[oracle.p.OFFSETS[i]+2+a]
                            for i, x in enumerate(h)) for a in range(7)]
        for stock, offers in bases.items():
            result[stock].append(tuple(oracle.native.winner([s+v for s, v in zip(base, private, strict=True)])
                                       for base in offers))
    return {stock: tuple(rows) for stock, rows in result.items()}


def _neighborhood(archive, entry):
    # Use one cold-start comparison for every extant allele. Keep silent
    # edits, clamped attempts and empty genomes in opportunity accounting.
    p = entry["person"]
    strands, width, _, _, _, gain = oracle.p.decode(archive["capture"])
    require(width == p["width"] and gain == 96, "unsupported archived width or gain")
    needs.factorial(archive, entry)  # reconstruct original inputs and factual action
    bases = _bases(p, entry["first"])
    n, u = p["energy"], p["uptake"]
    seq = ((n+1-u, n), (n+1+u, n))
    if seq[0][0] <= 0:
        return dict(seed=entry["seed"], uid=p["uid"], status="no_positive_prefix")
    calls = changed = expressed = 0
    before = _winners(strands, bases, seq)
    counts = {stock: Counter() for stock in STOCKS}
    witnesses = {}
    rows = []
    for side, site, delta in oracle.offered(strands):
        if side < 0:
            continue
        moved = oracle.modify(strands, side, site, delta)
        active = oracle.expressed(strands, side, site, delta)
        calls += 1
        changed += moved != strands
        expressed += active
        after = _winners(moved, bases, seq) if active else before
        rows.append((side, site, delta, after))
        for stock in STOCKS:
            result = _classify(after[stock])
            counts[stock].update(result)
            if result["solves"] and before[stock] != GOAL and stock not in witnesses:
                witnesses[stock] = dict(side=side, site=site, delta=delta,
                                        before=before[stock], after=after[stock])
    return dict(seed=entry["seed"], uid=p["uid"], status="assessed", width=width,
                readings=seq, attempts=calls, changed=changed, expressed=expressed,
                intact=before, totals=counts, first_gains=witnesses, responses_sha256=digest(rows))


def build():
    raw = (needs.DATA/"entries.jsonl").read_bytes()
    require(sha256(raw).hexdigest() == ENTRY_SHA, "needs entries differ from the frozen source")
    records = list(map(json.loads, raw.splitlines()))
    archived, selected, _ = needs.n.assignments()
    subjects = []
    for entry, archive in zip(records, selected, strict=True):
        require((entry["seed"], entry["uid"]) == (archive["seed"], int(archive["capture"]["agent"])),
                "archive subject mismatch")
        if entry["person"] is not None:
            subjects.append(_neighborhood(archive, entry))
    eligible = [r for r in subjects if r["status"] == "assessed"]
    summary = {}
    for stock in STOCKS:
        summary[stock] = dict(
            intact=sum(r["intact"][stock] == GOAL for r in eligible),
            gained=sum(stock in r["first_gains"] for r in eligible),
            solving_attempts=sum(r["totals"][stock]["solves"] for r in eligible),
            switching_attempts=sum(r["totals"][stock]["switches"] for r in eligible))
    return dict(scope="Controlled CPU readout only. Artificial input histories. No lifetime claim.",
                assignments=sum(map(len, archived.values())), sampled=len(selected),
                entered=len(subjects), assessed=len(eligible), entry_sha256=ENTRY_SHA,
                census_sha256=needs.n.PIN, empty=sum(r["width"] == 0 for r in eligible),
                reference=_constructed((1, -1, 1)), direct=_landscape(),
                attempts=sum(r["attempts"] for r in eligible),
                changed=sum(r["changed"] for r in eligible),
                expressed=sum(r["expressed"] for r in eligible),
                stocks=summary, subjects=subjects,
                routes={"A": "constructed readout", "B": "bounded direct enumeration",
                        "C": "bounded point-edit paths and archived neighbors",
                        "D": "unassessed introduction of capable or precursor organisms",
                        "E": "unassessed spontaneous emergence"})


def markdown(r):
    grid = r["direct"]
    lines = ["## Evolutionary accessibility", "", r["scope"], "",
             f"The constructed circuit scores {r['reference']['correct']}/6 choices. "
             f"{grid['solutions']} of {grid['combinations']} three-allele settings solve all six. "
             f"The nearest solution is {grid['minimum_edits']} point edits from the zero row. "
             f"One shortest path scores " + " → ".join(str(x['correct']) for x in grid['precursor_path']) +
             " out of six. This path says nothing about fitness between edits.", "",
             f"Among {r['assessed']} assessable entrants ({r['empty']} empty circuits), "
             f"{r['changed']} of {r['attempts']} signed edits changed an allele and "
             f"{r['expressed']} changed a coefficient. Each proposal faces both stock contexts.", "",
             "| Stock | Intact solutions | Individuals gaining a solution | Solving edits |",
             "|---|---:|---:|---:|"]
    for stock, s in r["stocks"].items():
        lines.append(f"| {stock} | {s['intact']} | {s['gained']} | {s['solving_attempts']} |")
    lines += ["", "Ecological establishment, precursors in competition and spontaneous emergence "
              "remain unassessed. The direct and historical searches use different fixed backgrounds."]
    return "\n".join(lines)
