"""Replay a locked three-probe comparison. No simulation, fit or external package required."""
import argparse
import csv
import io
from collections import defaultdict
from fractions import Fraction
from types import MappingProxyType

if __package__:
    from .data import HERE, check, encode, load
    from .policy import STRATEGIES, TIMES, choose
else:
    from data import HERE, check, encode, load
    from policy import STRATEGIES, TIMES, choose

ALL = (*STRATEGIES, "full")


class Broker:
    """One context and one schedule. The selector only receives already-paid binary answers."""
    def __init__(self, outcomes):
        self._outcomes = outcomes
        self.paid = {}

    def ask(self, t):
        check(len(self.paid) < 3, "Exhausted probe budget")
        check(t in TIMES and t in self._outcomes and t not in self.paid, "Unavailable or repeated probe")
        end, _ = self._outcomes[t]
        self.paid[t] = int(end > 0)


def replay(margins, outcomes, name):
    broker = Broker(outcomes)
    trace = []
    for _ in range(3):
        t, reason = choose(MappingProxyType(margins), MappingProxyType(broker.paid), name)
        broker.ask(t)
        trace.append((t, reason))
    return trace


def metrics(margins, outcomes, purchases):
    errors = [t for t in purchases if (margins[t] >= 0) != bool(outcomes[t][0])]
    reversal = any(a < b and not outcomes[a][0] and outcomes[b][0] for a in purchases for b in purchases)
    return dict(found=int(bool(errors)), errors=len(errors), reversal=int(reversal),
                pulse_ticks=sum(outcomes[t][1] for t in purchases))


def origin_mean(cells, strategy):
    """Average per-origin rates. Preserve exact fractions and exclude untested origins."""
    by_origin = defaultdict(list)
    for c in cells:
        by_origin[c["origin"]].append(c[strategy]["found"])
    if not by_origin:
        return None
    rates = [Fraction(sum(group), len(group)) for group in by_origin.values()]
    return str(sum(rates) / len(rates))


def summarize(cells):
    tested = [x for x in cells if x["eligible"]]
    cost = sum(x["control_ticks"] for x in cells)
    result = dict(contexts=len(cells), fields=len({x["field"] for x in cells}),
                  origins=len({x["origin"] for x in cells}), controls=2*len(cells), control_ticks=cost,
                  failed_controls=len(cells)-len(tested), intact_extinctions=sum(not x["intact"] for x in cells),
                  sustained_survivals=sum(bool(x["sustained"]) for x in cells),
                  tested_contexts=len(tested), tested_origins=len({x["origin"] for x in tested}))
    for name in ALL:
        def total(k):
            return sum(c[name][k] for c in tested)
        result[name] = dict(origin_mean_found=origin_mean(tested, name), contexts_found=total("found"),
                            errors_found=total("errors"), longer_rescue_contexts=total("reversal"),
                            missed_contexts=sum(c["full"]["found"]-c[name]["found"] for c in tested),
                            missed_errors=sum(c["full"]["errors"]-c[name]["errors"] for c in tested),
                            pulses=(5 if name=="full" else 3)*len(tested),
                            pulse_ticks=total("pulse_ticks"), ticks_with_controls=cost+total("pulse_ticks"))
    for name in ("fixed", "nearest"):
        differences = [c["adaptive"]["found"]-c[name]["found"] for c in tested]
        result["adaptive_vs_"+name] = dict(
            changed_third=sum(c["adaptive"]["third"] != c[name]["third"] for c in tested),
            wins=differences.count(1), ties=differences.count(0), losses=differences.count(-1))
    return result


def compare(meta, contexts):
    report = dict(meta)
    cells, inventory = [], []
    for ctx in contexts:
        margins, answers = ctx["margins"], ctx["answers"]
        group = "original" if ctx["origin"] == ctx["field"] else "additional"
        cell = {k: ctx[k] for k in ("origin", "field", "intact", "sustained", "control_ticks")}
        cell.update(group=group, eligible=bool(margins))
        cells.append(cell)
        if not margins:
            continue
        # Finish all allocations before allowing any unpurchased answers into the evaluator.
        plans = {n: replay(margins, answers, n) for n in STRATEGIES}
        for name, plan in plans.items():
            purchase = [t for t, _ in plan]
            cell[name] = dict(third=plan[-1][0], reason=plan[-1][1],
                              **metrics(margins, answers, purchase))
        cell["full"] = metrics(margins, answers, TIMES)
        for t in TIMES:
            end, ticks = answers[t]
            row = dict(origin=ctx["origin"], field=ctx["field"], group=group, duration=t,
                       margin_x2=margins[t], predicts=int(margins[t]>=0), end=end,
                       error=int((margins[t]>=0) != bool(end)), ticks=ticks)
            for name, plan in plans.items():
                row[name+"_step"] = next((i for i,(query,_) in enumerate(plan,1) if t == query), "")
            inventory.append(row)
    for k in ("original", "additional"):
        report[k] = summarize([c for c in cells if c["group"]==k])
    check(sum(report[k]["full"]["ticks_with_controls"] for k in ("original","additional"))
          == meta["reference_ticks"], "Reference cost mismatch")
    return report, cells, inventory


def tabulate(rows):
    if not rows:
        return b""
    buf = io.StringIO()
    w = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode()


def run(letter, audit=False):
    check(letter in tuple("ABCDE"), "Expected a single cohort letter")
    report, cells, inventory = compare(*load(letter))
    out = HERE / letter
    outputs = {"report.json": encode(report), "contexts.json": encode(cells),
               "pulses.csv": tabulate(inventory)}
    if not audit:
        out.mkdir(exist_ok=True)
    for file, raw in outputs.items():
        dest = out / file
        if not audit and not dest.exists():
            with dest.open("xb") as f:
                f.write(raw)
        check(dest.read_bytes() == raw, f"Report mismatch {dest}")
    for k in ("original","additional"):
        r = report[k]
        print(letter, k, f"{r['tested_contexts']}/{r['contexts']} matched contexts.",
              "Error-bearing contexts detected / ticks with controls:",
              ", ".join(f"{n} {r[n]['contexts_found']}/{r[n]['ticks_with_controls']}" for n in ALL))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cohorts", nargs="+", choices=list("ABCDE"))
    cli.add_argument("--audit", action="store_true", help="Compare all outputs, never write")
    opts = cli.parse_args()
    check(len(set(opts.cohorts)) == len(opts.cohorts), "Repeated cohort")
    for cohort in opts.cohorts:
        run(cohort, opts.audit)
