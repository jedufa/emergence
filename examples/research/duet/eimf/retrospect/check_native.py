"""Optional compiler-backed replay of the two historical W32 suffix cases."""
from hashlib import sha256
from itertools import combinations_with_replacement, product
from pathlib import Path

from ...autopilot.lifetime import persistence as p
from ...autopilot.lifetime.reversal import native
from .. import captures
from ..records import digest, encode, require
from . import explain

# Pin the direct comparison tools. The instructions also identify their
# enclosing source revision, including the transformed C++ dependencies.
PINS = {
    "autopilot/lifetime/reversal/actor.cpp": "5d53a1331d68954a8091b607cf898f1b75f5b0db234ad6414b501f2e0fda0f90",
    "autopilot/lifetime/reversal/native.py": "c09a232e95b27289585679e1e513e230aa86c71fd91abd4458e7cb9ba7e4e620",
    "autopilot/lifetime/persistence.py": "1f3af7e58e0bca990c5791d9b69cfb7f98470fec1418a8c65721aa756672b713",
    "experience/duplication/recurrence/experiment.cpp": "75895589b4992b90d1c2c41e98e2cb1b4f9d857d5b3682526cb2c3739e0d4913",
    "experience/duplication/recurrence/driver.py": "e7e32168a2aad5372fbaea71d6089f6813c7cfcaf0372e02ee407fef466eeb8e",
}


def _separators():
    # Independent combinatorial count in EXPLAIN.md. Repeated positions
    # permit a loss of two in one letter as well as a loss of one in two.
    for loss in range(3):
        for positions in combinations_with_replacement(range(8), loss):
            yield tuple((54 + positions.count(i)) if i % 2 else (62 - positions.count(i))
                        for i in range(8))


def _encode(case, cap):
    require(digest(cap) == case["capture_sha256"], "wrong capture")
    model = native.Model(cap)
    segments = []

    def segment(state, word, disabled=False):
        rows = []
        segments.append((tuple(state), disabled, rows))
        for x in word:
            state = model.step(state, x, disabled)
            scores = model.score(state)
            rows.append((x, *state, *scores, native.winner(scores)))
        return state, rows[-1][-1]

    prefix = p.decode(cap)[2]
    common = p.inputs(dict(cap, seed=str(case["origin"])), p.SEQUENCES.index("bounded"))
    require(digest(common) == case["common_sha256"], "wrong common input")
    pair = [segment(prefix, history + common)[0] for history in case["histories"]]
    require(list(map(list, pair)) == [r["state"] for r in case["search"]["initial"]], "endpoint mismatch")
    if case["search"]["status"] == "DISTINGUISHED":
        words = list(_separators())
        hybrids = sorted(set(product(*zip(*pair, strict=True))))
        require(len(set(words)) == 45 and len(hybrids) == 8, "coverage")
        for word, state in product(words, hybrids):
            expected = 5 if state[0] == pair[0][0] else 0
            require(segment(state, word)[1] == expected, "hybrid decision")
        early = [tuple(map(int, cap[k].split())) for k in ("factual_hidden", "altered_hidden")]
        require([segment(h, (56, 54))[1] for h in early] == [5, 0], "gap-zero control")
        disabled = [segment(h, words[0], True)[0] for h in pair]
        require(disabled[0] == disabled[1], "diagonal control")
        require(segment((0,)*model.n, words[0])[1] == 5, "reset control")
    else:
        probe = case["score_probe"]
        require([segment(h, (probe["nonzero"],))[1] for h in pair] == [0, 0], "score-only control")
    return native.encode(model, segments)


def check():
    root = Path(__file__).resolve().parents[2]
    for path, pin in PINS.items():
        require(sha256((root / path).read_bytes()).hexdigest() == pin, "native source drift: " + path)
    require(tuple(native.BUILDS) == ("main", "alt"), "unexpected native builds")
    result = explain.build()
    cases = [c for w in result["waves"] for c in w["cases"] if c["reason"] == "hidden_only"]
    source = iter(captures.archive())
    next(source)
    rows = {(r["tick"], r["origin"]): r for r in source}
    requests, traces = zip(*[_encode(c, rows[c["tick"], c["origin"]]["capture"])
                             for c in sorted(cases, key=lambda c: c["origin"])], strict=True)
    data, truth = b"".join(requests), b"".join(traces)
    require(sha256(data).hexdigest() == "274d7a335fa342ff667b0614db9c0dcfe1037b4b3a47a262becf91154789a209",
            "native input drift")
    require(sha256(truth).hexdigest() == "69786d596311134fcb2ba10575d5267bef22453f7b59827f683f3e328b1ded79",
            "native transcript drift")
    native.verify(data, truth)
    return dict(builds=list(native.BUILDS), segments=len(data.splitlines()), updates=len(truth.splitlines()),
                request_sha256=sha256(data).hexdigest(), transcript_sha256=sha256(truth).hexdigest())


if __name__ == "__main__":
    print(encode(check()).decode("ascii"))
