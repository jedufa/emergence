"""Deterministic fixture planning and matched outcome projection."""
from datetime import datetime, timezone
from pathlib import Path
import subprocess

from tools.assist import research
from .wire import encode, fail, sha

FIXTURE = "duet.vector4.fixture.v1"
REAL = "duet.vector4.panel.v1"
SURVIVAL = "duet.matched_survival.v1"
TICKS = "duet.tick_accounting.v1"
MAX_ROWS = 512
ENGINE = sha(FIXTURE.encode("ascii"))
ANALYSIS = sha(Path(__file__).read_bytes())
REGISTRY = "duet-gateway-fixture-v1"


def utc(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def source_revision():
    root = Path(__file__).resolve().parents[5]
    return subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()


def compile_fixture(proposal, first, plan_id, now, revision):
    if proposal["template"] != FIXTURE or proposal["engine_sha256"] != ENGINE:
        fail(422, "capability_unavailable", "This installation can compile only the synthetic template.")
    p = proposal["parameters"]
    labels = [arm["arm_id"] for arm in p["arms"]]
    control = p["control_arm"]
    if control not in labels:
        fail(422, "missing_control", "The control must name a planned arm.")
    founders = p["founders"]
    rows = founders * len(labels)
    if rows > MAX_ROWS:
        fail(422, "row_limit", "Fixture assignment count exceeds the installed limit.")
    horizon = p["prefix_ticks"] + p["challenge_ticks"]
    logical_ticks = rows * horizon
    reserved_bytes = 16_384 + 128 * rows
    budget = proposal["budget"]
    if logical_ticks > budget["max_logical_world_ticks"] or reserved_bytes > budget["max_artifact_bytes"]:
        fail(422, "insufficient_budget", "The budget does not cover the planned bounds.")
    if first + 2 * founders > 2**32:
        fail(503, "allocation_exhausted", "The fixture key space is exhausted.")
    spec = dict(name=plan_id, backend="cuda", first=first, field_first=first + founders,
                stride=1, founders=founders, prefix=p["prefix_ticks"], ticks=p["challenge_ticks"],
                arms=[[a["arm_id"], a["mode"], a["law"], a["intervention"]] for a in p["arms"]],
                contrasts=[[arm, control] for arm in labels if arm != control])
    try:
        native = research.artifacts(spec)["plan.txt"]
    except ValueError:
        fail(422, "invalid_design", "Expected unique native conditions and valid matched arm names.")
    estimate = dict(assigned_rows=rows, independent_founders=founders,
                    max_logical_world_ticks=logical_ticks, max_successful_physical_world_ticks=logical_ticks,
                    estimated_gpu_seconds=None, reserved_bytes=reserved_bytes,
                    elapsed_cap_seconds=budget["max_elapsed_seconds"],
                    estimate_method="logical tick ceiling; synthetic fixture only")
    plan = dict(id=plan_id, native_plan_sha256=sha(native), source_revision=revision, engine_sha256=ENGINE,
                registry_revision=REGISTRY, analysis_sha256=ANALYSIS, allocation_id="allocation-" + plan_id,
                proposal=proposal, estimate=estimate, created_at=utc(now), expires_at=utc(now + 600))
    return dict(plan, plan_sha256=sha(encode(plan))), native, first + 2 * founders


def rows_for(native, start, stop):
    """Fixture outcomes are explicitly synthetic and stable across restart."""
    rows = []
    for line in native.splitlines()[start:stop]:
        seed, mode, law, action, field, prefix, ticks = map(int, line.split())
        entry = (seed + mode + field) % 7 != 0
        alive = entry and (seed + mode + law + action) % 5 > 1
        rows.append((entry, alive, prefix + ticks if entry else 1))
    return rows


def summary_values(proposal, rows):
    p = proposal["parameters"]
    labels = [arm["arm_id"] for arm in p["arms"]]
    n = p["founders"]
    control = p["control_arm"]
    counts = []
    outcomes = {}
    observed_founders = set()
    for i, label in enumerate(labels):
        values = {founder: row for founder, row in enumerate(rows[i::len(labels)])}
        observed_founders.update(values)
        entrants = sum(row[0] for row in values.values())
        saved = sum(row[1] for row in values.values())
        outcomes[label] = values
        counts.append(dict(arm_id=label, assigned_rows=n, observed_rows=len(values),
                           early_extinctions=len(values) - entrants, challenge_entrants=entrants,
                           survived_challenge=saved, missing_rows=n - len(values),
                           informative_controls=entrants if label == control else 0))
    contrasts = []
    for label in labels:
        if label == control:
            continue
        a, b = outcomes[label], outcomes[control]
        pairs = a.keys() & b.keys()
        paired = research.contrast({k: a[k][1] for k in pairs}, {k: b[k][1] for k in pairs}, None, False) if pairs else None
        wins, losses = (paired["wins"], paired["losses"]) if paired else (0, 0)
        contrasts.append(dict(comparison_id=f"contrast-{len(contrasts)+1}", control_arm=control,
                              treatment_arm=label, unit="founder", planned_pairs=n,
                              complete_pairs=len(pairs), informative_pairs=wins + losses,
                              positive_pairs=wins, negative_pairs=losses,
                              tied_pairs=len(pairs) - wins - losses, excluded_pairs=n - len(pairs),
                              effect=(wins - losses) / len(pairs) if pairs else None, uncertainty=None))
    return dict(independent_founders=n, observed_founders=len(observed_founders),
                early_extinctions=sum(row["early_extinctions"] for row in counts),
                missing_rows=n * len(labels) - len(rows), arms=counts, contrasts=contrasts,
                controls=["All-founder final-active endpoint; missing assignments separated from early deaths.",
                          "Challenge entrants and survivors are reported by arm."],
                contradictions=[])
