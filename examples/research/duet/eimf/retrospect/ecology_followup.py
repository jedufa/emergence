"""Week 3: Reproducible unrewarded D2/V2 ecological establishment follow-up.

Tests spontaneous emergence and establishment of adaptive computation across
five matched regimes on fresh disjoint CPU origins (zero target reward, zero
engineered controllers seeded):

  1. ``baseline_slow``         — pop=64, blank_p=0.10, switch_p=0.05, mut=1/4, cost=1
  2. ``baseline_low_mut``      — pop=64, blank_p=0.10, switch_p=0.05, mut=1/16, cost=1
  3. ``crowded_sparse_pause``  — pop=128, blank_p=0.03, switch_p=0.02, mut=1/4, cost=1
  4. ``fast_volatile_cost2``   — pop=64, blank_p=0.15, switch_p=0.15, mut=1/4, cost=2
  5. ``pattern7_1edit_access`` — identical ecology & costs to ``baseline_slow``,
                                 allowing direct 1-edit legal transitions between
                                 single-sign rows (1/4) and gather-both (7) by
                                 relaxing the illegal-pattern-5 barrier via a
                                 symmetric bit-toggle shortcut (still ZERO target
                                 reward and equal energy cost!).

Directly tests the Week 2 falsifiable prediction: does relaxing the illegal
pattern-5 mutation barrier unlock spontaneous ``adaptive_taster`` info-seeking,
or does the probing energy cost (-1 blank, -9 bad meal) prevent establishment?
"""
from __future__ import annotations

from random import Random

from .. import signed_schedule as ss
from .. import yield_bounds
from ..records import integer
from .d2 import machine as d2m

SCHEMA = "eimf.week3.ecology-followup.v2"
DEFAULT_BASE_SEED = 2026122990
REGIMES = (
    dict(name="baseline_slow", pop=64, blank_p=0.10, switch_p=0.05, mut_inv=4, gather_cost=1, pattern7_shortcut=False),
    dict(name="baseline_low_mut", pop=64, blank_p=0.10, switch_p=0.05, mut_inv=16, gather_cost=1, pattern7_shortcut=False),
    dict(name="crowded_sparse_pause", pop=128, blank_p=0.03, switch_p=0.02, mut_inv=4, gather_cost=1, pattern7_shortcut=False),
    dict(name="fast_volatile_cost2", pop=64, blank_p=0.15, switch_p=0.15, mut_inv=4, gather_cost=2, pattern7_shortcut=False),
    dict(name="pattern7_1edit_access", pop=64, blank_p=0.10, switch_p=0.05, mut_inv=4, gather_cost=1, pattern7_shortcut=True),
)
LEGAL_PATS = (0, 1, 3, 4, 6, 7)


def _is_adaptive_probe(word: int) -> bool:
    seq = ((1, 1), (1, 1), (-1, 1), (1, -1), (1, -1), (-1, -1), (-1, 1), (-1, 1))
    s = ok = 0
    for cue, ps in seq:
        bit = 3 * s + 1 + cue
        g = (word >> bit) & 1
        net = -1 - g + g * (8 if cue == ps else -8)
        if g == int(cue == ps):
            ok += 1
        s = (word >> (12 + 4 * bit + 2 * (net > 0))) & 3
    return ok >= 6


def _taster_word(p0: int) -> int:
    w = 0
    act = (4 if p0 else 1, 1 if p0 else 4, 7, 0)
    for r in range(4):
        w |= act[r] << (3 * r)
        for si in range(3):
            for rose in (0, 1):
                j = 3 * r + si
                if r == 3:
                    dest = 0
                elif si == 1:
                    dest = 2
                else:
                    offer_p = int(si == 2)
                    eat = (r == 2) or (r == 0 and offer_p == p0) or (r == 1 and offer_p != p0)
                    dest = ((0 if (offer_p if rose else offer_p ^ 1) == p0 else 1) if eat else r)
                w |= dest << (12 + 4 * j + 2 * rose)
    return w


def _wsls_word() -> int:
    w = 0
    act = (1, 4, 1, 4)
    for r in range(4):
        p = r & 1
        w |= act[r] << (3 * r)
        for si, sym in enumerate(("A", ".", "B")):
            for rose in (0, 1):
                j = 3 * r + si
                if sym == ".":
                    dest = p
                else:
                    eat = int(sym == "B") == p
                    dest = (p ^ 1) if (eat and rose == 0) else p
                w |= dest << (12 + 4 * j + 2 * rose)
    return w


def _mutate_word(cg: int, rng: Random, *, pattern7_shortcut: bool) -> tuple[int, bool]:
    bp = rng.randrange(60)
    cand = cg ^ (1 << bp)
    if bp >= 12:
        return cand, True
    row_idx = bp // 3
    pat = (cand >> (3 * row_idx)) & 7
    if pat not in (2, 5):
        return cand, True
    if pattern7_shortcut and pat == 5:
        # Bridge illegal pattern 5 (0b101) directly to legal gather-both 7 (0b111),
        # making gather-both 1 edit away from single-sign preferences 1 and 4!
        bridged = (cand & ~(7 << (3 * row_idx))) | (7 << (3 * row_idx))
        return bridged, True
    return cg, False


def build(*, n_origins: int = 128, ticks: int = 1024, base_seed: int = DEFAULT_BASE_SEED) -> dict:
    """Run all five ecological regimes across fresh disjoint V2 unseen_irregular origins."""
    integer(n_origins, 4, 512)
    integer(ticks, 64, 4096)

    tracker_cfs = {d2m.canonical(f"tracker:{s}", "free") for s in range(4)}
    taster_cfs = {d2m.canonical(_taster_word(p0), "free") for p0 in (0, 1)}
    wsls_cf = d2m.canonical(_wsls_word(), "free")

    summary = {}
    for r_idx, cfg in enumerate(REGIMES):
        surv = births = edits = adapt_ever = adapt_term = tracker_ever = taster_ever = wsls_ever = pat7_rows_seen = 0
        for i in range(n_origins):
            seed = base_seed + r_idx * 10000 + i
            rng = Random(seed)
            pop = []
            for _ in range(cfg["pop"]):
                a = LEGAL_PATS[rng.randrange(6)]
                b = LEGAL_PATS[rng.randrange(6)]
                code = rng.randrange(4096)
                g = (a + 8 * b) * 65
                for j in range(24):
                    g |= ((code >> (j % 12)) & 1) << (12 + 2 * j)
                pop.append([g, 0, 64])
            sch = ss.v2_schedule(seed + 500000, ticks, mode="unseen_irregular",
                                 switch_prob=cfg["switch_p"], blank_prob=cfg["blank_p"])
            seen_a = seen_tr = seen_ta = seen_w = False
            gc = cfg["gather_cost"]
            for st in sch["steps"]:
                if not pop:
                    break
                blank, pol = st["blank"], st["polarity"]
                kids = []
                nxt = []
                for g, s, e in pop:
                    cue = 0 if blank else (2 * rng.randrange(2) - 1)
                    bit = 3 * s + 1 + cue
                    take = (g >> bit) & 1
                    net = (-1 - gc * take) if cue == 0 else (-1 - gc * take + take * (8 if cue == pol else -8))
                    e += net
                    if e <= 0:
                        continue
                    ns = (g >> (12 + 4 * bit + 2 * (net > 0))) & 3
                    if e >= 128:
                        e -= 64
                        births += 1
                        cg = g
                        if rng.randrange(cfg["mut_inv"]) == 0:
                            cg, accepted = _mutate_word(cg, rng, pattern7_shortcut=cfg["pattern7_shortcut"])
                            if accepted:
                                edits += 1
                                if any(((cg >> (3 * r)) & 7) == 7 for r in range(4)):
                                    pat7_rows_seen += 1
                                if _is_adaptive_probe(cg):
                                    seen_a = True
                                cf = d2m.canonical(cg, "free")
                                if cf in tracker_cfs:
                                    seen_tr = True
                                if cf in taster_cfs:
                                    seen_ta = True
                                if cf == wsls_cf:
                                    seen_w = True
                        kids.append([cg, 0, 64])
                    nxt.append([g, ns, e])
                pop = nxt
                for k in kids:
                    if len(pop) < cfg["pop"]:
                        pop.append(k)
                    else:
                        pop[rng.randrange(cfg["pop"])] = k
            adapt_ever += int(seen_a)
            tracker_ever += int(seen_tr)
            taster_ever += int(seen_ta)
            wsls_ever += int(seen_w)
            if pop:
                surv += 1
                if any(_is_adaptive_probe(c[0]) for c in pop):
                    adapt_term += 1

        summary[cfg["name"]] = dict(
            config=dict(cfg, n=n_origins, ticks=ticks),
            surviving=surv,
            survival_rate=surv / n_origins,
            survival_ci95=yield_bounds.interval(surv, n_origins)["interval"],
            total_births=births,
            total_edits=edits,
            edits_with_pattern7_row=pat7_rows_seen,
            origins_ever_adaptive=adapt_ever,
            origins_terminal_adaptive=adapt_term,
            origins_ever_wsls=wsls_ever,
            origins_ever_tracker=tracker_ever,
            origins_ever_taster=taster_ever,
        )

    return dict(
        status="COMPLETE",
        schema=SCHEMA,
        schedule_mode="v2_unseen_irregular_deleaked",
        total_fresh_origins=n_origins * len(REGIMES),
        base_seed=base_seed,
        summary=summary,
        execution_authority=False,
    )
