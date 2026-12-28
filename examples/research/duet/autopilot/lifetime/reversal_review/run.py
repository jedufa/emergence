"""Draw the registered review sample, verify development and independently rescore."""

import argparse
import csv
import json
from math import comb
from pathlib import Path
import tempfile

from . import development as dev
from .observer import Controller, accuracy, assess, canonical, digest, require

HERE = dev.HERE
SOURCE = HERE.parent / "reversal"
STRATA = ("flagged", "unflagged", "lost", "ineligible")
DESIGNS = {
    "level": "d845b1a359d0ef718f65278bc7ac043f89052e8cbbc0147c166981e55f2281bf",
    "order": "1b1e86adb401b55a2eeb9ae33f3d0295dc7bbe9d152dbb9e89a1601ec22d39eb",
}


def stratum(row, assay):
    reached = row["ticks"] > dev.SAMPLE
    require(0 < row["ticks"] <= 57600 and reached == bool(row["sample_active"])
            and (row["ticks"] == 57600 or row["end_active"] == 0)
            and 0 <= row["eligible"] == len(row["roster"]) <= row["sample_active"] <= 512,
            "exposure")
    cap = row["capture"]
    require(assay["census_sha256"] == digest(canonical(row)), "unbound census")
    require((cap is not None) == bool(row["eligible"]) and type(assay["screen"]) is bool
            and assay["uid"] == (int(cap["agent"]) if cap else None), "sample coverage")
    if cap is None:
        status = "ineligible" if reached else "lost"
        require(assay["status"] == status and not assay["screen"]
                and not assay.get("branches"), "missing sample status")
        return status
    require(assay["status"] == "tested" and assay["eligible"] == row["eligible"]
            and all(assay[k] == int(cap[k]) for k in ("age", "site", "slot", "width")), "assay identity")
    arms = {"informative", "opposite", "steady", "sham", "scrambled", "noise", "reset", "ablated"}
    require(len(assay["probes"]) == 2 and set(assay["branches"]) == arms
            and all(len(b["actions"]) == len(b["feedback"]) == 64
                    and set(b["actions"]) <= set("0123456") and set(b["feedback"]) <= set("+-.")
                    for b in assay["branches"].values()), "incomplete assay")
    return "flagged" if assay["screen"] else "unflagged"


def draw(family, group, seeds):
    def key(seed):
        message = f"duet-reversal-review-v1/{family}/{group}/{seed}"
        return digest(message.encode("ascii")), seed
    require(group in STRATA and len(set(seeds)) == len(seeds), "invalid stratum")
    n = len(seeds) if group in ("flagged", "ineligible") else (len(seeds) + 9) // 10
    return sorted(seeds, key=key)[:n]


def load(family, folder):
    design = (SOURCE / family / "assignments.csv").read_bytes()
    require(digest(design) == DESIGNS[family], "assignment file changed")
    keys = [int(r["seed"]) for r in csv.DictReader(design.decode().splitlines())
            if r["arm"] == "informative"]
    require(len(set(keys)) == len(keys) == 256, "assignment coverage")
    raw = [(folder / (family + suffix)).read_bytes() for suffix in (".jsonl", "-assay.jsonl")]
    rows, assays = ([json.loads(line) for line in blob.splitlines()] for blob in raw)
    require([b"".join(map(canonical, seq)) for seq in (rows, assays)] == raw, "record encoding")
    groups = {name: [] for name in STRATA}
    records = {}
    for seed, row, assay in zip(keys, rows, assays, strict=True):
        require(row["seed"] == seed == assay["seed"], "assay identity")
        groups[stratum(row, assay)].append(seed)
        records[seed] = row, assay
    return groups, records, dict(census_sha256=digest(raw[0]), assay_sha256=digest(raw[1]))


def examine(family, row, assay, history):
    cap = row["capture"]
    if cap is None:
        require(history is None, "history without sample")
        return dict(screen=None, informative_accuracy=None, differences=[])

    def numbers(key):
        return list(map(int, cap[key].split()))
    net = Controller(numbers("first_strand"), numbers("second_strand"),
                     numbers("native_scores"), int(cap["gain"]))
    factual = net.advance(net.zero, history)
    require(len(history) == int(cap["age"]) and list(factual) == numbers("factual_hidden")
            and history[-7:] == numbers("oldest_first")
            and list(net.advance(net.zero, history[:-7])) == numbers("prefix"), "snapshot mismatch")
    result = assess(family, row["seed"], net, factual)
    differences = [k for k, v in result.items() if canonical(assay[k]) != canonical(v)]
    return dict(screen=result["screen"], differences=differences,
                informative_accuracy=accuracy(result["branches"]["informative"]),
                both_correct=[probe["both_correct"] for probe in result["probes"]],
                observer_sha256=digest(canonical(result)))


def upper_zero(N, n):
    """Largest number of cases for which zero observed has probability >= .05."""
    require(0 <= n <= N, "sample size")
    return max(m for m in range(N - n + 1) if 20 * comb(N - m, n) >= comb(N, n))


def fraction(x, n):
    return round(x / n, 8) if n else None


def summarize(groups, reviewed):
    strata = {}
    for group, keys in groups.items():
        N, n = len(keys), sum(r["stratum"] == group for r in reviewed)
        require(n == (N if group in ("flagged", "ineligible") else (N + 9) // 10), "sample coverage")
        strata[group] = dict(population=N, reviewed=n, fraction=fraction(n, N), weight=fraction(N, n))
    negative = [r for r in reviewed if r["stratum"] == "unflagged"]
    N, n = len(groups["unflagged"]), len(negative)
    captured = N + len(groups["flagged"])

    def estimate(key):
        count = sum(r[key] for r in negative)
        total = count * N / n if n else 0
        return dict(observed=count, estimated_total=round(total, 8),
                    per_captured=fraction(total, captured), per_assigned=fraction(total, 256))

    missed = estimate("screen")
    if not missed["observed"]:
        missed["upper_count_95"] = upper_zero(N, n)
    return dict(strata=strata, missed=missed,
                unflagged_informative_accuracy=estimate("informative_accuracy"),
                disagreements=[r["seed"] for r in reviewed if r["differences"]])


def audit(folder, exe=None, prior=()):
    retained = {r["seed"]: r for r in prior}
    results, ledger = {}, []
    for family in DESIGNS:
        groups, records, identities = load(family, folder)
        rows = []
        for group, keys in groups.items():
            for seed in draw(family, group, keys):
                row, assay = records[seed]
                if exe:
                    observed, proof = dev.develop(exe, seed)
                    require(canonical(observed) == canonical(row), f"development disagreement {seed}")
                else:
                    proof = {k: retained[seed][k] for k in ("history", "raw_sha256")}
                review = examine(family, row, assay, proof["history"])
                rows.append(dict(family=family, stratum=group, seed=seed, uid=assay["uid"],
                                 census_row_sha256=digest(canonical(row)), **proof, **review))
                if exe:
                    print(family, group, seed, "checked", flush=True)
        results[family] = dict(**identities, **summarize(groups, rows))
        ledger.extend(rows)
    return results, b"".join(map(canonical, ledger))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=SOURCE / "data")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--develop", action="store_true", help="repeat native development too")
    mode.add_argument("--record", action="store_true", help="first run including development")
    args = cli.parse_args()
    files = HERE / "data"
    if args.record or args.develop:
        with tempfile.TemporaryDirectory() as work:
            exe, sources = dev.build(Path(work))
            results, ledger = audit(args.folder, exe)
    else:
        sources = (files / "native.sources").read_bytes()
        prior = map(json.loads, (files / "audit.jsonl").read_bytes().splitlines())
        results, ledger = audit(args.folder, prior=prior)
    summary = dict(families=results, audit_sha256=digest(ledger), sources_sha256=digest(sources),
                   plan_sha256=digest((HERE / "PLAN.md").read_bytes()))
    report = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode()
    print(report.decode(), end="")
    if args.record:
        files.mkdir(exist_ok=True)
    for name, raw in (("native.sources", sources), ("audit.jsonl", ledger), ("summary.json", report)):
        path = files / name
        if args.record and not path.exists():
            with path.open("xb") as out:
                out.write(raw)
        else:
            require(path.read_bytes() == raw, f"changed review {name}")
    require(not any(stats["disagreements"] for stats in results.values()), "reader disagreement")


if __name__ == "__main__":
    main()
