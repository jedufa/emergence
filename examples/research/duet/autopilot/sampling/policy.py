"""Frozen three-query policies. Only signed margins and purchased answers enter."""
TIMES = (256, 320, 384, 448, 512)
STRATEGIES = ("fixed", "nearest", "adaptive")


def choose(margins, answers, strategy):
    if strategy not in STRATEGIES or set(margins) != set(TIMES):
        raise ValueError("Invalid policy or margin grid")
    if len(answers) == 0:
        return 256, "short_anchor"
    if len(answers) == 1 and set(answers) == {256}:
        return 512, "long_anchor"
    if set(answers) != {256, 512} or any(v not in (0, 1) for v in answers.values()):
        raise ValueError("Expected the two endpoint outcomes")
    if strategy == "fixed":
        return 384, "fixed_midpoint"
    candidates = TIMES[1:-1]
    reason = "nearest"
    if strategy == "adaptive":
        if answers[256] == answers[512]:
            conflicts = [t for t in candidates if (margins[t] >= 0) != answers[256]]
            candidates = conflicts or candidates
            reason = "challenge_flat_response" if conflicts else "flat_no_conflict"
        else:
            reason = "split_endpoints"
    return min(candidates, key=lambda t: (abs(margins[t]), abs(t-384), t)), reason
