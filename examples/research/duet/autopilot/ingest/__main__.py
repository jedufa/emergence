"""Print one aggregate report. Never write into a source trial."""
import argparse
import json
from . import import_trial, TrialError


def main():
    parser = argparse.ArgumentParser(prog="python3 -BS -m ingest", description=__doc__)
    parser.add_argument("folder", help="completed vector4 trial directory")
    parser.add_argument("--diagnostic", help="path to a finished diagnostic.json")
    parser.add_argument("--plan-sha256", help="expected lowercase digest of cases.txt")
    parser.add_argument("--output-sha256", help="expected lowercase digest of results.csv")
    parser.add_argument("--engineering", action="store_true",
                        help="report unmatched controls and suppress all comparisons")
    try:
        summary = import_trial(**vars(parser.parse_args()))
    except TrialError as error:
        parser.exit(2, f"invalid trial: {error}\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
