"""Reconstruct paired tables and subtract the pilot without imputing a single outcome."""
from dataclasses import dataclass, field
import json
from itertools import combinations

if __package__:
    from . import verify as v
else:
    import verify as v

# mode, transmission law, intervention at the challenge
BLANK, COPY, FRESH = [(i, 0, 0) for i in range(3)]
RULES = ("blank", "copy", "fresh")
RESPONSES = {"lag3": (0, 4), "withdraw": (0, 1), "row3": (0, 2), "exchange": (2, 0)}


def label(condition):
    m, law, action = condition
    if law == action == 0:
        return RULES[m]
    return RULES[m] + "_" + next(k for k, x in RESPONSES.items() if x == (law, action))


@dataclass
class Cohort:
    size: int
    # Inclusive intersections. Repeated panels constrain cells, never add sample size.
    entry: dict = field(default_factory=dict)
    alive: dict = field(default_factory=dict)
    shared: dict = field(default_factory=dict)

    def put(self, table, key, value):
        v.require(table.setdefault(key, value) == value, f"discordant repeated count {key}")

    def add(self, plan, record):
        v.require(plan["founders"] == self.size, "cohort size")
        conditions = v.check_plan(plan)
        s = record["summary"]
        for arm in s["arms"]:
            c = conditions[arm["arm_id"]]
            self.put(self.entry, c[0], arm["challenge_entrants"])
            self.put(self.alive, c, arm["survived_challenge"])
        for x in s["contrasts"]:
            c, t = conditions[x["control_arm"]], conditions[x["treatment_arm"]]
            self.put(self.shared, frozenset((c, t)), self.alive[c] - x["negative_pairs"])

    def intersection(self, a, b):
        if a == b:
            return self.alive[a]
        if frozenset((a, b)) in self.shared:
            return self.shared[frozenset((a, b))]
        # A zero margin implies zero shared successes, including fresh in the pilot.
        if min(self.alive[a], self.alive[b]) == 0:
            return 0
        return None

    def net(self, pilot):
        """Return the disjoint suffix. Keep an unidentified pair unknown."""
        out = Cohort(self.size - pilot.size)
        v.require(out.size > 0, "prefix order")
        for m, n in self.entry.items():
            out.entry[m] = n - pilot.entry[m]
            v.require(0 <= out.entry[m] <= out.size, "non-nested entry counts")
        for c, n in self.alive.items():
            out.alive[c] = n - pilot.alive[c]
            v.require(0 <= out.alive[c] <= out.entry[c[0]], "non-nested survival")
        for pair, n in self.shared.items():
            a, b = pair
            if a not in pilot.alive or b not in pilot.alive:
                continue
            joint = pilot.intersection(a, b)
            if joint is not None:
                out.shared[pair] = n - joint
                out.pair(a, b)
        return out

    def pair(self, c, t):
        joint = self.intersection(c, t)
        if joint is None:
            return None
        losses, gains = self.alive[c] - joint, self.alive[t] - joint
        neither = self.size - joint - losses - gains
        v.require(min(joint, losses, gains, neither) >= 0, "infeasible paired cells")
        if c[0] == t[0]:
            v.require(self.size - neither <= self.entry[c[0]], "infeasible shared entry")
        return dict(retained=joint, losses=losses, gains=gains, neither=neither,
                    net=gains-losses, effect_pp=round(100*(gains-losses)/self.size, 5))


def joint_bounds(n, a, b, c, ab, ac, bc):
    """Integer bounds over all feasible anonymous three-way tables."""
    low = max(0, ab+ac-a, ab+bc-b, ac+bc-c)
    high = min(ab, ac, bc, n-a-b-c+ab+ac+bc)
    v.require(low <= high, "infeasible growth table")
    def cells(t):
        single = a+b+c-2*(ab+ac+bc)+3*t
        union = a+b+c-ab-ac-bc+t
        return dict(blank_only=a-ab-ac+t, copy_only=b-ab-bc+t, fresh_only=c-ac-bc+t,
                    blank_copy_only=ab-t, blank_fresh_only=ac-t, copy_fresh_only=bc-t,
                    all_three=t, none=n-union, any=union, exactly_one=single)
    left, right = cells(low), cells(high)
    result = {k: sorted((left[k], right[k])) for k in left}
    # The ratio of two affine expressions is monotone wherever the denominator is positive.
    ratios = [x['exactly_one']/x['any'] for x in (left, right) if x['any']]
    result['fraction_single'] = sorted(ratios) if len(ratios) == 2 else None
    result['majority_identified'] = bool(ratios) and len(ratios) == 2 and min(ratios) > .5
    return result


def key_check(start, stop):
    # The full recipe includes the pilot. Verify it shares no keys with the suffix.
    keys = v.keys(stop)
    origins, fields = map(set, zip(*keys))
    overlap = origins & fields
    involved = [i for i, (a, b) in enumerate(keys) if a in overlap or b in overlap]
    if start in (792, 2048):
        # Keep key coincidences with the known prefix in the sensitivity
        # analysis even though its outcome cells have been subtracted.
        n_prefix = sum(i < start for i in involved)
        return dict(cross_role=len(overlap), touched=len(involved)-n_prefix,
                    touched_in_prefix=n_prefix)
    v.require(not any(i < start for i in involved), "cross-role pilot overlap")
    return dict(cross_role=len(overlap), touched=len(involved))


def summarize(cohort, start=0):
    out = dict(assigned=cohort.size, keys=key_check(start, start+cohort.size),
               entrants={RULES[m]: n for m, n in sorted(cohort.entry.items())},
               survivors={label(k): n for k, n in sorted(cohort.alive.items())},
               paired={}, sensitivity={})
    for control in (BLANK, COPY, FRESH):
        if control not in cohort.alive:
            continue
        mode = control[0]
        pairs = {}
        for op, (law, action) in RESPONSES.items():
            t = (mode, law, action)
            if t in cohort.alive:
                pair = cohort.pair(control, t)
                if pair is not None:
                    pairs[op] = pair
                    out["paired"][label(control)+"_vs_"+label(t)] = pair
        if "lag3" in pairs and "exchange" in pairs:
            s = cohort.alive[control]
            lag = pairs["lag3"]["losses"]
            losses = [p["losses"] for k, p in pairs.items() if k != "lag3"]
            gap = lag - max(losses)
            expected = {"exchange"} if control == BLANK else {"exchange", "row3", "withdraw"}
            missing = sorted(expected - pairs.keys())
            out["sensitivity"][label(control)] = dict(
                missing_structural=missing,
                compared_structural=sorted(expected & pairs.keys()),
                min_loss_gap=gap,
                positive_gap_guaranteed_removing_all_touched=max(0, gap-out["keys"]["touched"]),
                positive_gap_guaranteed_removing_overlapping_fields=max(0, gap-out["keys"]["cross_role"]),
                lost_on_substitution_retained_in_all_structural=None if missing else [max(0, lag-sum(losses)), min(lag, s-max(losses))],
                exchange_both_directions=min(pairs["exchange"]["losses"],pairs["exchange"]["gains"])>0)
    for a, b in [(BLANK,COPY),(FRESH,COPY),(FRESH,BLANK),(BLANK,(2,2,0))]:
        if a in cohort.alive and b in cohort.alive:
            out["paired"][label(a)+"_vs_"+label(b)] = cohort.pair(a,b)
    rules = (BLANK,COPY,FRESH)
    if all(k in cohort.alive for k in rules):
        shared = [cohort.intersection(a,b) for a,b in combinations(rules,2)]
        if None not in shared:
            out["growth"] = joint_bounds(cohort.size, *(cohort.alive[k] for k in rules), *shared)
    return out


def nested_copy_bounds(cohorts):
    """Post hoc worst-case losses using measured intervals of the ordered panel."""
    keys = v.keys(8192)
    a, b = map(set, zip(*keys))
    overlap = a & b
    comparisons = {"withdraw": (1, 0, 1), "row3": (1, 0, 2), "exchange": (1, 2, 0)}
    bounds = dict.fromkeys(comparisons, 0)
    intervals = []
    for lo, hi in ((38, 792), (792, 2048), (2048, 8192)):
        suffix = cohorts[hi].net(cohorts[lo])
        # Each retained structural success contributes one to the gap
        # only when substitution has eliminated all successes.
        v.require(suffix.alive[(1, 0, 4)] == 0, "substitution survivor in suffix")
        touched = sum(x in overlap or y in overlap for x, y in keys[lo:hi])
        retained = {k: suffix.pair(COPY, c)["retained"] for k, c in comparisons.items()}
        for k, count in retained.items():
            bounds[k] += max(0, count - touched)
        intervals.append(dict(start=lo, stop=hi, touched=touched, retained=retained))
    return dict(intervals=intervals, minimum_loss_gaps=bounds)


def enumerate_growth(cohort):
    """Enumerate the eight disjoint cells as an independent check on the bounds.

    Iterate over the three-way intersection. The other seven cells then
    follow from pair totals, margins and the number assigned. Unidentified
    pairs cannot be treated as zero.
    """
    rules = (BLANK, COPY, FRESH)
    ab, ac, bc = (cohort.intersection(a,b) for a,b in combinations(rules, 2))
    v.require(None not in (ab, ac, bc), "missing growth pair")
    a, b, c = (cohort.alive[rule] for rule in rules)
    rows = []
    for t in range(min(ab, ac, bc) + 1):
        double = ab-t, ac-t, bc-t
        single = a-t-double[0]-double[1], b-t-double[0]-double[2], c-t-double[1]-double[2]
        any_alive = sum(single) + sum(double) + t
        none = cohort.size-any_alive
        if min(*single, *double, none) < 0:
            continue
        row = dict(zip(("blank_only", "copy_only", "fresh_only",
                        "blank_copy_only", "blank_fresh_only", "copy_fresh_only"),
                       single + double))
        row.update(none=none, all_three=t, any=any_alive, exactly_one=sum(single))
        rows.append(row)
    v.require(rows, "no feasible table")
    bounds = joint_bounds(cohort.size, a, b, c, ab, ac, bc)
    for k in rows[0]:
        v.require([min(row[k] for row in rows), max(row[k] for row in rows)] == bounds[k],
                  "growth bounds mismatch")
    return rows


def removal_sensitivity(out):
    """Worst-case signs after allowing the loss of up to m touched indices.

    Each origin contributes -1, 0 or +1. A worst-case deletion first
    removes positives for a lower bound and negatives for an upper bound.
    A joint outcome among three growth rules is unknown, so retain every
    admissible cell count when evaluating the majority.
    """
    m = out["keys"]["touched"]
    result = {"deletion_budget": m, "loss_gap": {}, "net_growth": {}}
    pairs = out["paired"]
    for rule in RULES:
        prefix = rule + "_vs_" + rule + "_"
        lag = pairs.get(prefix + "lag3")
        if lag is None:
            continue
        for arm in ("exchange", "withdraw", "row3"):
            structural = pairs.get(prefix + arm)
            if structural is None:
                continue
            delta = lag["losses"] - structural["losses"]
            result["loss_gap"][rule + "_" + arm] = dict(
                observed=delta, lower=delta - min(m, lag["losses"], structural["retained"]),
                upper=delta + min(m, structural["losses"], lag["retained"]))
    for label in ("blank_vs_copy", "fresh_vs_copy", "fresh_vs_blank"):
        pair = pairs.get(label)
        if pair:
            result["net_growth"][label] = [pair["net"] - min(m, pair["gains"]),
                                            pair["net"] + min(m, pair["losses"])]
    if "growth" in out:
        # The count of singles minus multi-rule successes increases with
        # the triple intersection, so the first endpoints occur together.
        single = out["growth"]["exactly_one"][0]
        any_alive = out["growth"]["any"][0]
        result["minimum_single_minus_multiple"] = 2*single - any_alive - min(single, m)
    return result


def analyze(panels):
    cohorts, engines = {}, set()
    for plan, record in panels.values():
        if record["state"] == "completed":
            engines.add(record["engine_sha256"])
            n = plan["founders"]
            cohorts.setdefault(n,Cohort(n)).add(plan,record)
    v.require(len(engines)==1 and 38 in cohorts, "missing pilot or changed engine")
    result = {}
    for n, cohort in sorted(cohorts.items()):
        result[str(n)] = summarize(cohort)
        if n>38:
            result[f"{n}-38"] = summarize(cohort.net(cohorts[38]),38)
        if n == 2048:
            v.require(792 in cohorts, "missing 792 prefix")
            result["2048-792"] = summarize(cohort.net(cohorts[792]), 792)
    if 8192 in cohorts and 2048 in cohorts:
        tail = cohorts[8192].net(cohorts[2048])
        out = result["8192-2048"] = summarize(tail, 2048)
        out["removal"] = removal_sensitivity(out)
        if "growth" in out:
            out["feasible_growth"] = enumerate_growth(tail)
    required = {COPY, (1, 0, 4), (1, 0, 1), (1, 0, 2), (1, 2, 0)}
    if all(n in cohorts and required <= cohorts[n].alive.keys()
           and all(cohorts[n].intersection(COPY, c) is not None for c in required)
           for n in (38, 792, 2048, 8192)) and cohorts[8192].alive[(1, 0, 4)] == 0:
        result["8192-38"]["nested_copy_bounds"] = nested_copy_bounds(cohorts)
    return result


if __name__ == "__main__":
    print(json.dumps(analyze(v.verify()), indent=2, sort_keys=True))
