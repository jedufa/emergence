"""Fixed fixture sets; pilot and held-out are explicitly separate invocations."""
import argparse
import json
from .assay import CATEGORIES, evaluate, candidate


def calibrate(start, n):
    counts = {str(f):{k:0 for k in CATEGORIES} for f in (0,1)}
    coverage = {str(f):0 for f in (0,1)}
    any_null = {str(f):0 for f in (0,1)}
    for f in (0,1):
        for seed in range(start,start+n):
            found = []
            for kind in CATEGORIES:
                result = evaluate(seed,f,kind)
                passed = candidate(result)
                counts[str(f)][kind]+=passed
                found.append(passed)
                coverage[str(f)]+=result['informative']['exposure']==[16,16,16]
            any_null[str(f)]+=any(found[1:])
    return dict(start=start, n_per_family=n, fixtures=list(CATEGORIES),
                passes=counts, any_null=any_null, full_exposure=coverage,
                scope="synthetic controls only; no evolved agent or native world")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--held-out",action="store_true")
    args=cli.parse_args()
    print(json.dumps(calibrate(100000 if args.held_out else 1000,100),sort_keys=True,indent=2))
