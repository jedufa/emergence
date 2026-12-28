"""Offline cross-check of the pinned, upstream CPU control archive from stdin."""
from hashlib import sha256
import json
import sys
from . import HEADER, SOURCE, TrialError, _contrasts, _parse, _require, _work

ARCHIVE = "ea0b32521ba26b0ef24a8352bcf31a1e7cbf78a1a53d60a46f00aa4f7d43695e"


def check(data):
    _require(sha256(data).hexdigest() == ARCHIVE, "archive digest mismatch")
    saved = json.loads(data)["results"]
    _require(len(saved) == 18 and all(r["passed"] and
             sha256(r["row"].encode()).hexdigest() == r["row_sha256"] for r in saved),
             "invalid archived rows")
    plan = "".join(" ".join(map(str, r["case"]))+"\n" for r in saved).encode()
    stdout = "".join(r["row"]+"\n" for r in saved).encode()
    rows, roots = _parse(plan, stdout, HEADER+stdout.replace(b" ", b","))
    work = _work(rows, roots)
    _require(work["development_roots"] == 6 and work["extinct_roots"] == 1
             and work["logical_ticks"] == 1089856 and work["executed_ticks"] == 398656,
             "unexpected work reconstructed from archive")
    try:
        _contrasts(rows, False)
    except TrialError as error:
        _require(str(error) == "2 missing control matches, first intervention at row 11",
                 "unexpected rejection")
    else:
        raise TrialError("strict mode accepted unpaired archive")
    reduced = {key: r for n, (key, r) in enumerate(rows.items(), 1) if n not in (11, 12)}
    pairs = sum(c["live_pairs"] for c in _contrasts(reduced, False)["comparisons"])
    _require(pairs == 10, "unexpected comparison count")
    return dict(source_contract=SOURCE, archive_sha256=ARCHIVE, cpu_rows=len(rows),
                shared_prefix_work_model=work, gpu_stream_checked=False,
                unmatched=_contrasts(rows, True)["missing_control_matches"],
                strict_subset_rows=len(reduced), strict_subset_live_pairs=pairs)


if __name__ == "__main__":
    try:
        print(json.dumps(check(sys.stdin.buffer.read(1 << 20)), sort_keys=True, indent=2))
    except TrialError as error:
        sys.exit(f"invalid archive: {error}")
