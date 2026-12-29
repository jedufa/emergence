"""Versioned signed-marker schedules, toggle-on-blank regression, and leakage audits.

V1 reproduces ``examples/research/duet/shared/controller.hpp`` ``phase()`` semantics
strictly as a permanent regression fixture showing that every blank announces a
polarity reversal. V1 files remain untouched. V2 decouples blanks from reversals,
randomizes initial polarity and switch times from recorded seeds, and provides
statistical/correlation/mutual-information leakage auditing over auxiliary cues.
"""
from __future__ import annotations

from hashlib import sha256
import math
from typing import Sequence

from .records import digest, encode, require

SCHEMA = "eimf.signed-marker-schedule.v2"
SCHEMA_V1 = "eimf.signed-marker-schedule.v1"
V2_MODES = (
    "irregular",
    "blanks_no_reversal",
    "reversals_no_blank",
    "steady",
    "unseen_irregular",
)
AUX_FEATURES = ("age", "uid", "tick_parity", "blank_parity", "stock", "location")
_LOG2 = math.log(2.0)


def _draw_u64(domain: str, *parts: object) -> int:
    raw = sha256(encode([domain, *parts])).digest()
    return int.from_bytes(raw[:8], "big")


def _draw_unit(domain: str, *parts: object) -> float:
    return _draw_u64(domain, *parts) / float(1 << 64)


def _draw_rank(domain: str, seed: int, tick: int) -> int:
    return _draw_u64(domain, seed, "marker_rank", tick) & 1023


def _check_int(value: object, name: str, *, low: int | None = None) -> int:
    require(type(value) is int, f"{name} must be an int")
    if low is not None:
        require(value >= low, f"{name} must be >= {low}")
    return value


def _check_prob(value: object, name: str) -> float:
    require(isinstance(value, (int, float)) and not isinstance(value, bool),
            f"{name} must be a real number")
    out = float(value)
    require(math.isfinite(out) and 0.0 <= out <= 1.0, f"{name} must be in [0, 1]")
    return out


def _seal_schedule(body: dict) -> dict:
    out = dict(body)
    out["sha256"] = digest(body)
    return out


def v1_phase(gap_ticks: Sequence[int], tick: int) -> tuple[bool, bool]:
    """Exact replica of ``duet::phase`` in ``shared/controller.hpp``.

    Each entry in ``gap_ticks`` is a visible span length followed by one blank
    tick. Polarity reverses exactly once immediately after each blank tick.
    """
    period = sum(g + 1 for g in gap_ticks)
    flips = (tick // period) * len(gap_ticks)
    rem = tick % period
    for g in gap_ticks:
        if rem <= g:
            return rem == g, bool(flips & 1)
        rem -= g + 1
        flips += 1
    return False, False


def v1_schedule(
    gap_ticks: tuple[int, ...],
    total_ticks: int,
    seed: int = 0,
) -> dict:
    """Build a V1 schedule matching ``controller.hpp`` ``phase()`` semantics."""
    gaps = tuple(gap_ticks)
    require(1 <= len(gaps) <= 16, "gap_ticks must contain 1 to 16 entries")
    for g in gaps:
        _check_int(g, "gap_ticks entry", low=0)
    _check_int(total_ticks, "total_ticks", low=0)
    _check_int(seed, "seed")

    domain = SCHEMA_V1
    steps: list[dict] = []
    switch_ticks: list[int] = []
    blank_ticks: list[int] = []
    prev_polarity: int | None = None

    for tick in range(total_ticks):
        blank, reversed_flag = v1_phase(gaps, tick)
        polarity = -1 if reversed_flag else 1
        switched = prev_polarity is not None and polarity != prev_polarity
        rank = _draw_rank(domain, seed, tick)
        cue_sign = 0 if blank else (-1 if rank < 512 else 1)
        steps.append(
            {
                "tick": tick,
                "blank": blank,
                "polarity": polarity,
                "switched": switched,
                "cue_sign": cue_sign,
                "marker_rank": rank,
            }
        )
        if switched:
            switch_ticks.append(tick)
        if blank:
            blank_ticks.append(tick)
        prev_polarity = polarity

    body = {
        "schema": SCHEMA_V1,
        "seed": seed,
        "mode": "v1_blank_announces_reversal",
        "gap_ticks": list(gaps),
        "total_ticks": total_ticks,
        "initial_polarity": 1,
        "switch_ticks": switch_ticks,
        "blank_ticks": blank_ticks,
        "steps": steps,
    }
    return _seal_schedule(body)


def v2_schedule(
    seed: int,
    total_ticks: int,
    *,
    mode: str = "irregular",
    switch_prob: float = 0.04,
    blank_prob: float = 0.08,
    initial_polarity: int | None = None,
    dwell_range: tuple[int, int] = (8, 32),
) -> dict:
    """Build a V2 signed-marker schedule decoupling blanks from reversals.

    Modes:
    - ``irregular``: independent memoryless switch and blank Bernoulli processes.
    - ``blanks_no_reversal``: independent blanks with constant polarity.
    - ``reversals_no_blank``: independent switches with zero blank ticks.
    - ``steady``: constant polarity with zero blank ticks.
    - ``unseen_irregular``: disjoint hash domain using irregular bounded dwells
      in ``dwell_range`` (with randomized initial phase) and independent blanks.
    """
    _check_int(seed, "seed")
    _check_int(total_ticks, "total_ticks", low=0)
    require(mode in V2_MODES, f"unsupported mode {mode!r}; expected one of {V2_MODES}")
    sw_p = _check_prob(switch_prob, "switch_prob")
    bl_p = _check_prob(blank_prob, "blank_prob")
    require(type(dwell_range) is tuple and len(dwell_range) == 2,
            "dwell_range must be a 2-tuple of ints")
    lo, hi = dwell_range
    _check_int(lo, "dwell_range[0]", low=1)
    _check_int(hi, "dwell_range[1]", low=lo)

    domain = f"{SCHEMA}:unseen" if mode == "unseen_irregular" else f"{SCHEMA}:{mode}"
    if initial_polarity is None:
        init_pol = -1 if (_draw_u64(domain, seed, "initial_polarity") & 1) else 1
    else:
        require(type(initial_polarity) is int and initial_polarity in (-1, 1),
                "initial_polarity must be -1, 1, or None")
        init_pol = initial_polarity

    next_switch: int | None = None
    if mode == "unseen_irregular" and sw_p > 0.0:
        # Randomize the first dwell across [1, hi] so tick 0 does not phase-lock switches.
        next_switch = 1 + (_draw_u64(domain, seed, "dwell", 0) % hi)
    dwell_idx = 1

    polarity = init_pol
    steps: list[dict] = []
    switch_ticks: list[int] = []
    blank_ticks: list[int] = []

    for tick in range(total_ticks):
        switched = False
        if tick > 0:
            if mode in ("irregular", "reversals_no_blank"):
                if _draw_unit(domain, seed, "switch", tick) < sw_p:
                    switched = True
            elif mode == "unseen_irregular" and next_switch is not None and tick == next_switch:
                switched = True
                span = hi - lo + 1
                step_dwell = lo + (_draw_u64(domain, seed, "dwell", dwell_idx) % span)
                dwell_idx += 1
                next_switch = tick + step_dwell
        if switched:
            polarity = -polarity

        if mode in ("reversals_no_blank", "steady"):
            blank = False
        else:
            blank = _draw_unit(domain, seed, "blank", tick) < bl_p

        rank = _draw_rank(domain, seed, tick)
        cue_sign = 0 if blank else (-1 if rank < 512 else 1)
        steps.append(
            {
                "tick": tick,
                "blank": blank,
                "polarity": polarity,
                "switched": switched,
                "cue_sign": cue_sign,
                "marker_rank": rank,
            }
        )
        if switched:
            switch_ticks.append(tick)
        if blank:
            blank_ticks.append(tick)

    body = {
        "schema": SCHEMA,
        "seed": seed,
        "mode": mode,
        "total_ticks": total_ticks,
        "switch_prob": sw_p,
        "blank_prob": bl_p,
        "dwell_range": [lo, hi],
        "initial_polarity": init_pol,
        "switch_ticks": switch_ticks,
        "blank_ticks": blank_ticks,
        "steps": steps,
    }
    return _seal_schedule(body)


def _betacf(a: float, b: float, x: float) -> float:
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _beta_ppf(a: float, b: float, p: float) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _betainc(a, b, mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial confidence interval."""
    if n <= 0:
        return 0.0, 1.0
    low = 0.0 if k == 0 else _beta_ppf(float(k), float(n - k + 1), alpha / 2.0)
    high = 1.0 if k == n else _beta_ppf(float(k + 1), float(n - k), 1.0 - alpha / 2.0)
    return low, high


def _gammaincc(s: float, x: float) -> float:
    """Upper regularized incomplete gamma function Q(s, x)."""
    if x <= 0.0:
        return 1.0
    if x < s + 1.0:
        ap = s
        term = 1.0 / s
        total = term
        for _ in range(300):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * 1.0e-12:
                break
        p = total * math.exp(-x + s * math.log(x) - math.lgamma(s))
        return max(0.0, min(1.0, 1.0 - p))
    fpmin = 1.0e-300
    b = x + 1.0 - s
    c = 1.0 / fpmin
    d = 1.0 / max(b, fpmin)
    h = d
    for i in range(1, 300):
        an = -i * (i - s)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1.0e-12:
            break
    q = math.exp(-x + s * math.log(x) - math.lgamma(s)) * h
    return max(0.0, min(1.0, q))


def _chi2_sf(stat: float, df: int) -> float:
    if df <= 0 or stat <= 0.0:
        return 1.0
    return _gammaincc(0.5 * df, 0.5 * stat)


def toggle_on_blank_accuracy(steps: list[dict], initial_state: int = 0) -> dict:
    """Evaluate the 2-state toggle-on-blank shortcut ignoring harvest feedback.

    Predicts ``+1`` when ``state == 0`` and ``-1`` when ``state == 1``, then
    flips ``state ^= 1`` after observing a blank tick (matching V1 causal order
    in ``controller.hpp`` where polarity changes on the tick after each blank).
    """
    require(type(initial_state) is int and initial_state in (0, 1),
            "initial_state must be 0 or 1")
    state = initial_state
    n_total = 0
    n_correct = 0
    n_non_blank = 0
    n_non_blank_correct = 0
    n_blanks = 0
    n_switches = 0
    blanks_followed_by_switch = 0
    switches_preceded_by_blank = 0
    prev_blank = False

    for step in steps:
        polarity = step["polarity"]
        blank = bool(step["blank"])
        switched = bool(step.get("switched", False))
        predicted = 1 if state == 0 else -1
        correct = predicted == polarity

        n_total += 1
        if correct:
            n_correct += 1
        if not blank:
            n_non_blank += 1
            if correct:
                n_non_blank_correct += 1
        if blank:
            n_blanks += 1
        if switched:
            n_switches += 1
            if prev_blank:
                switches_preceded_by_blank += 1
        if prev_blank and switched:
            blanks_followed_by_switch += 1

        if blank:
            state ^= 1
        prev_blank = blank

    acc = n_correct / n_total if n_total else 0.0
    nb_acc = n_non_blank_correct / n_non_blank if n_non_blank else 0.0
    ci_low, ci_high = clopper_pearson_ci(n_correct, n_total)
    nb_low, nb_high = clopper_pearson_ci(n_non_blank_correct, n_non_blank)

    return {
        "initial_state": initial_state,
        "n_total": n_total,
        "n_correct": n_correct,
        "accuracy": acc,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "n_non_blank": n_non_blank,
        "n_non_blank_correct": n_non_blank_correct,
        "non_blank_accuracy": nb_acc,
        "non_blank_ci95_low": nb_low,
        "non_blank_ci95_high": nb_high,
        "n_blanks": n_blanks,
        "n_switches": n_switches,
        "blanks_followed_by_switch": blanks_followed_by_switch,
        "switches_preceded_by_blank": switches_preceded_by_blank,
        "shortcut_detected": bool(n_total > 0 and acc > 0.70 and ci_low > 0.55),
        "consistent_with_chance": bool(n_total > 0 and ci_low <= 0.50 <= ci_high),
    }


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = 0.0
    syy = 0.0
    sxy = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        dy = y - my
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    denom = math.sqrt(sxx * syy)
    return 0.0 if denom == 0.0 else max(-1.0, min(1.0, sxy / denom))


def _discretize(xs: list[float], max_bins: int = 8) -> tuple[list[int], int]:
    distinct = sorted(set(xs))
    if len(distinct) <= 16:
        mapping = {v: i for i, v in enumerate(distinct)}
        return [mapping[v] for v in xs], len(distinct)
    # Quantile edges for continuous / high-cardinality metadata (e.g. age, uid, stock).
    n = len(xs)
    bins = max(2, min(max_bins, int(math.sqrt(n / 5.0)) or 2))
    ordered = sorted(xs)
    edges = [ordered[(i * n) // bins] for i in range(1, bins)]
    out: list[int] = []
    for v in xs:
        idx = 0
        while idx < len(edges) and v > edges[idx]:
            idx += 1
        out.append(idx)
    uniq = sorted(set(out))
    remap = {u: i for i, u in enumerate(uniq)}
    return [remap[u] for u in out], len(uniq)


def _entropy_bits(labels: list[int], k: int) -> float:
    n = len(labels)
    if n == 0 or k <= 1:
        return 0.0
    counts = [0] * k
    for v in labels:
        counts[v] += 1
    h = 0.0
    for c in counts:
        if c:
            p = c / n
            h -= p * math.log(p, 2)
    return h


def _mutual_info(xs_bin: list[int], kx: int, ys_bin: list[int], ky: int) -> tuple[float, float]:
    n = len(xs_bin)
    if n == 0 or kx <= 1 or ky <= 1:
        return 0.0, 0.0
    cx = [0] * kx
    cy = [0] * ky
    cxy: dict[tuple[int, int], int] = {}
    for x, y in zip(xs_bin, ys_bin):
        cx[x] += 1
        cy[y] += 1
        key = (x, y)
        cxy[key] = cxy.get(key, 0) + 1
    mi = 0.0
    for (x, y), c in cxy.items():
        pxy = c / n
        mi += pxy * math.log((c * n) / (cx[x] * cy[y]), 2)
    mi = max(0.0, mi)
    hy = _entropy_bits(ys_bin, ky)
    return mi, hy


def _extract_meta_values(meta: dict | None, key: str, n_steps: int) -> list[float] | None:
    if meta is None or key not in meta:
        return None
    val = meta[key]
    if isinstance(val, (list, tuple)):
        require(len(val) == n_steps, f"metadata[{key!r}] length {len(val)} != {n_steps}")
        return [float(v) for v in val]
    require(isinstance(val, (int, float)) and not isinstance(val, bool),
            f"metadata[{key!r}] must be numeric or a per-step sequence")
    return [float(val)] * n_steps


def audit_leakage(
    schedules: list[dict],
    *,
    metadata: list[dict] | None = None,
    alpha: float = 0.001,
    corr_threshold: float = 0.15,
    mi_threshold_bits: float = 0.15,
) -> dict:
    """Audit statistical, correlation, and MI leakage against polarity & switch events.

    Audited features: ``age`` (tick), ``uid``, ``tick_parity`` (``tick % 2``),
    ``blank_parity`` (``blank_count_before % 2``), ``stock``, and ``location``.
    Also checks the V1 structural timing leak ``prev_blank -> switched``.

    ``metadata`` may supply per-schedule dicts whose values are either scalars
    (broadcast across steps) or per-step numeric lists.
    """
    require(len(schedules) > 0, "schedules must be non-empty")
    if metadata is not None:
        require(len(metadata) == len(schedules), "metadata length must match schedules")
    require(0.0 < alpha < 1.0, "alpha must be in (0, 1)")
    require(corr_threshold > 0.0 and mi_threshold_bits > 0.0, "thresholds must be positive")

    feature_vals: dict[str, list[float]] = {k: [] for k in AUX_FEATURES}
    polarity_y: list[float] = []
    switched_y: list[float] = []
    prev_blank_x: list[float] = []
    prev_blank_switch_y: list[float] = []

    total_switches = 0
    for idx, sched in enumerate(schedules):
        steps = sched["steps"]
        meta = metadata[idx] if metadata is not None else None
        n_steps = len(steps)
        meta_cols = {k: _extract_meta_values(meta, k, n_steps) for k in AUX_FEATURES}
        blank_count = 0
        prev_blank = False
        for t_idx, step in enumerate(steps):
            tick = int(step["tick"])
            pol = 1.0 if step["polarity"] > 0 else 0.0
            sw = 1.0 if step.get("switched", False) else 0.0
            if sw:
                total_switches += 1
            polarity_y.append(pol)
            switched_y.append(sw)
            if t_idx > 0:
                prev_blank_x.append(1.0 if prev_blank else 0.0)
                prev_blank_switch_y.append(sw)

            age_val = meta_cols["age"][t_idx] if meta_cols["age"] is not None else float(tick)
            tp_val = meta_cols["tick_parity"][t_idx] if meta_cols["tick_parity"] is not None else float(tick % 2)
            bp_val = meta_cols["blank_parity"][t_idx] if meta_cols["blank_parity"] is not None else float(blank_count % 2)
            feature_vals["age"].append(age_val)
            feature_vals["tick_parity"].append(tp_val)
            feature_vals["blank_parity"].append(bp_val)
            for opt_key in ("uid", "stock", "location"):
                col = meta_cols[opt_key]
                if col is not None:
                    feature_vals[opt_key].append(col[t_idx])
            if step["blank"]:
                blank_count += 1
            prev_blank = bool(step["blank"])

    n_samples = len(polarity_y)
    # Polarity is piecewise constant within each dwell; count independent segments for G-test df.
    n_eff_polarity = min(n_samples, max(2, len(schedules) + total_switches))
    n_eff_switch = n_samples

    pending_tests: list[tuple[str, str, list[float], list[float], int]] = []
    for feat in AUX_FEATURES:
        xs = feature_vals[feat]
        if len(xs) == n_samples and n_samples >= 2:
            pending_tests.append((feat, "polarity", xs, polarity_y, n_eff_polarity))
            pending_tests.append((feat, "switched", xs, switched_y, n_eff_switch))
    if len(prev_blank_x) >= 2:
        pending_tests.append(("prev_blank", "switched", prev_blank_x, prev_blank_switch_y, len(prev_blank_x)))

    n_tests = max(1, len(pending_tests))
    # Account for optional LSB parity checks on integer-valued high-cardinality features.
    lsb_eligible: dict[tuple[str, str], list[int]] = {}
    for feat, target, xs, _ys, _neff in pending_tests:
        if feat in ("age", "uid", "stock", "location") and len(set(xs)) > 16:
            if all(float(v).is_integer() for v in xs):
                bits = [int(v) & 1 for v in xs]
                if len(set(bits)) == 2:
                    lsb_eligible[(feat, target)] = bits
                    n_tests += 1
    bonferroni_alpha = alpha / n_tests

    results: dict[str, dict] = {}
    leaked_pairs: list[str] = []
    leaked_features: set[str] = set()

    for feat, target, xs, ys, n_eff in pending_tests:
        r = _pearson(xs, ys)
        xs_bin, kx = _discretize(xs)
        ys_bin = [int(v) for v in ys]
        ky = len(set(ys_bin))
        mi_bits, target_h = _mutual_info(xs_bin, kx, ys_bin, ky)
        df = max(0, (kx - 1) * (ky - 1))
        g_stat = 2.0 * n_eff * _LOG2 * mi_bits
        p_val = _chi2_sf(g_stat, df)
        mi_ratio = mi_bits / target_h if target_h > 0.0 else 0.0

        effect_hit = abs(r) >= corr_threshold or mi_bits >= mi_threshold_bits
        leaked = bool(df > 0 and effect_hit and p_val < bonferroni_alpha)

        lsb_mi_bits = None
        lsb_p_val = None
        bits = lsb_eligible.get((feat, target))
        if bits is not None and ky > 1:
            l_mi, _ = _mutual_info(bits, 2, ys_bin, ky)
            l_df = ky - 1
            l_g = 2.0 * n_eff * _LOG2 * l_mi
            l_p = _chi2_sf(l_g, l_df)
            lsb_mi_bits = l_mi
            lsb_p_val = l_p
            if l_mi >= mi_threshold_bits and l_p < bonferroni_alpha:
                leaked = True

        if feat == "prev_blank" and target == "switched":
            tp = sum(1 for x, y in zip(xs, ys) if x == 1.0 and y == 1.0)
            pos_x = sum(1 for x in xs if x == 1.0)
            pos_y = sum(1 for y in ys if y == 1.0)
            if pos_x >= 2 and pos_y >= 2 and tp == pos_x == pos_y:
                leaked = True

        pair_key = f"{feat}->{target}"
        results[pair_key] = {
            "feature": feat,
            "target": target,
            "available": True,
            "n_samples": len(xs),
            "n_effective": n_eff,
            "pearson_r": r,
            "mutual_information_bits": mi_bits,
            "target_entropy_bits": target_h,
            "mi_ratio": mi_ratio,
            "g_stat": g_stat,
            "df": df,
            "p_value": p_val,
            "lsb_mutual_information_bits": lsb_mi_bits,
            "lsb_p_value": lsb_p_val,
            "bonferroni_alpha": bonferroni_alpha,
            "leaked": leaked,
        }
        if leaked:
            leaked_pairs.append(pair_key)
            leaked_features.add(feat)

    missing_features = [f for f in AUX_FEATURES if len(feature_vals[f]) != n_samples]
    for feat in missing_features:
        for target in ("polarity", "switched"):
            results[f"{feat}->{target}"] = {
                "feature": feat,
                "target": target,
                "available": False,
                "n_samples": 0,
                "n_effective": 0,
                "pearson_r": None,
                "mutual_information_bits": None,
                "target_entropy_bits": None,
                "mi_ratio": None,
                "g_stat": None,
                "df": 0,
                "p_value": None,
                "lsb_mutual_information_bits": None,
                "lsb_p_value": None,
                "bonferroni_alpha": bonferroni_alpha,
                "leaked": False,
            }

    return {
        "schema": "eimf.signed-marker-leakage-audit.v1",
        "n_schedules": len(schedules),
        "n_samples": n_samples,
        "alpha": alpha,
        "bonferroni_alpha": bonferroni_alpha,
        "corr_threshold": corr_threshold,
        "mi_threshold_bits": mi_threshold_bits,
        "available_features": [f for f in AUX_FEATURES if f not in missing_features],
        "missing_features": missing_features,
        "pairs": results,
        "leaked_pairs": sorted(leaked_pairs),
        "leaked_features": sorted(leaked_features),
        "passed": len(leaked_pairs) == 0,
    }
