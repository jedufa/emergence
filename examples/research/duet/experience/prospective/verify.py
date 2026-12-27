"""Match the two audits to the original panel and rebuild the six derived CSVs."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[4]))
from examples.research.duet.experience.prospective import assembly, childless, dosage, family, study


def check_table(path, rows):
    rows = list(rows)
    text = StringIO()
    writer = csv.DictWriter(text, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if path.read_bytes() != text.getvalue().encode():
        raise ValueError(f"{path.name} disagrees with the source measurements")


def verify(path):
    path = Path(path)
    panel = list(study.decode(path/"panel.csv"))
    results = list(assembly.decode(path/"assembly.csv", panel))
    selected = family.choose(results)
    if selected is None:
        raise ValueError("the archived family could not be located")
    seed, case = selected
    draws = family.validate(path/"family.csv", case, dict(panel)[seed]["intact"])
    _, outcomes, _, _ = childless.validate(path/"childless.csv", panel)
    # Check that the designated short lifetime still meets its retrospective rule.
    examples = []
    for key, d in panel:
        x, y = d["intact"][-1], d["first"][-1]
        if x["children"] == y["children"] == 0 and bool(x["active"]) != bool(y["active"]):
            examples.append((x["decisions_seen"], key, x["uid"]))
    if min(examples, default=None) != (5, childless.SEED, childless.UID):
        raise ValueError("shortest childless difference does not match the panel")
    derived = {
        "effects.csv": study.effects(panel),
        "carriers.csv": study.carriers(panel),
        "cohorts.csv": assembly.summarize(results),
        "examples.csv": assembly.examples(results),
        "outcomes.csv": draws,
        "impact.csv": outcomes.values(),
    }
    for name, rows in derived.items():
        check_table(path/name, rows)
    files = ("panel.csv", "assembly.csv", "family.csv", "childless.csv", "dosage.csv", *derived)
    windows = [v for _, d in panel for a in study.ARMS for v in d[a]]
    first = [d["intact"][-1] for _, d in panel]
    if any(d["intact"][-1]["first_flip"] != d["first"][-1]["first_flip"] for _, d in panel):
        raise ValueError("first difference changed before the two action paths diverged")
    return {
        "origins": len(panel),
        "dosage": dosage.validate(path/"dosage.csv", panel, results),
        "windows": len(windows),
        "ticks": sum(v["ticks"] for v in windows),
        "births": sum(v["births"] for v in windows),
        "first_carriers_with_changed_choices": sum(v["flips"] > 0 for v in first),
        "first_carriers_with_offspring": sum(v["children"] > 0 for v in first),
        "first_carriers_with_transmission": sum(v["transfers"] > 0 for v in first),
        "marked_copies_at_shock": sum(d["intact"][23]["copies"] for _, d in panel),
        "childless_reversals": len(examples),
        "family_seed": seed,
        "family_agent": case["born_child"],
        "family_tick": case["tick"],
        "sha256": {name: sha256((path/name).read_bytes()).hexdigest() for name in sorted(files)},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    print(json.dumps(verify(args.folder), indent=2, sort_keys=True))
