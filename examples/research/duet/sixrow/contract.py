"""Versioned request and checkpoint contracts for <=6-row durable evolution.

Enforces:
- Request schema ``eiel.sixrow_evolution.request.v1`` with immutable
  ``horizon_ticks`` separated from ``chunk_ticks`` and ``resume_cursor``.
- Strict ``1 <= rows <= 6`` evolving-controller limit (zero 96B state table
  inside evolving agents).
- ``experimental_status="unqualified"`` and ``erg_commissioned=False``.
- Explicit segregation of ``inactive`` and ``adaptive`` as diagnostic-only
  references outside evolving populations.
- Canonical little-endian checkpoint format ``DUET_SIXROW_CKPT_V1`` with
  fail-closed validation and SHA-256 integrity.
"""
from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
import struct
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
NATIVE_DIR = REPO / "engine/perf/cuda_full_evolution_v2/native"
CUDA_SHARED_DIR = HERE.parent / "experience/cuda"

SCHEMA_REQUEST = "eiel.sixrow_evolution.request.v1"
SCHEMA_CHECKPOINT = "DUET_SIXROW_CKPT_V1"
CKPT_MAGIC = b"DUET_SIXROW_CKPT_V1\0"  # 20 bytes
CKPT_VERSION = 1

W32_PIN = "cfada1c0c3b97a66be37ed16de445bc6f12626b4aed8c5979df7031628ce46a3"
SERIAL_HOST_PIN = "7d96b005c00d09ccf03cad7fe247ed2f084d06f3db4b485d885050554eaf3fd7"

MIN_ROWS = 1
MAX_ROWS = 6
CAPACITY = 512
SITES = 1024
ACTIONS = 7
FEATURES = 16
STRAND_BASES = 90
OFFSETS = (0, 10, 22, 36, 52, 70, 90)

EVOLVING_ARMS = ("active", "masked", "uninformative", "baseline")
DIAGNOSTIC_ARMS = ("inactive", "adaptive")
ALL_ARMS = EVOLVING_ARMS + DIAGNOSTIC_ARMS

SCHEDULE_MODES = (
    "irregular",
    "blanks_no_reversal",
    "reversals_no_blank",
    "steady",
    "unseen_irregular",
)
UNCERTAINTY_MODES = ("spatial", "temporal", "mixed")
UNINFORMATIVE_MODES = ("unrelated", "omitted")

# Canonical little-endian layout matching engine/perf/cuda_full_evolution_v2/native
# and examples/research/duet/sixrow/sixrow_engine.hpp.
W32_ROW_BYTES = 265472
CONFIG_FIELDS = (
    "origin", "field_seed", "schedule_seed", "arm", "max_rows", "init_rows",
    "cost", "sched_mode", "switch_thresh_u32", "blank_thresh_u32",
    "dwell_lo", "dwell_hi", "init_polarity_code", "bad_rank_count",
    "good_bad_rank_count", "cue_rel_u32", "uncertainty_mode", "block_ticks",
    "uptake_base", "movement_cost", "carrying_base", "carrying_variation",
    "growth_base", "growth_variation", "mutation_prob_per_1024",
    "resize_prob_per_1024", "uninf_mode", "wdl_damage",
    "jungle_damage_threshold", "eed_loss_shift", "horizon_ticks",
)
CONFIG_FMT = f"<{len(CONFIG_FIELDS)}I"
CONFIG_BYTES = struct.calcsize(CONFIG_FMT)  # 124 bytes
assert CONFIG_BYTES == 124

STRAND_FMT = "<90bBB3I"
STRAND_BYTES = struct.calcsize(STRAND_FMT)  # 104 bytes
GENES_BYTES = 2 * STRAND_BYTES + 4  # 212 bytes
NET_BYTES = 6 * 4 + 6 + 15 + 6 * 7 + 1  # 88 bytes
OBS_FMT = "<8i16b7i7i"
OBS_BYTES = struct.calcsize(OBS_FMT)  # 104 bytes
SCHED_FMT = "<i5I"
SCHED_BYTES = struct.calcsize(SCHED_FMT)  # 24 bytes
assert (STRAND_BYTES, GENES_BYTES, NET_BYTES, OBS_BYTES, SCHED_BYTES) == (
    104, 212, 88, 104, 24
)

# Persisted Overlay layout (excludes 1024-byte write-before-read spoiled scratch).
OVERLAY_FIELDS = (
    ("config", "I", len(CONFIG_FIELDS)),
    ("sched", "I", 6),
    ("genes", "B", CAPACITY * GENES_BYTES),
    ("net", "B", CAPACITY * NET_BYTES),
    ("gen_depth", "I", CAPACITY),
    ("agent_mutations", "I", CAPACITY),
    ("agent_paid", "I", CAPACITY),
    ("births_as_parent", "I", CAPACITY),
    ("decisions", "I", CAPACITY),
    ("gathers", "I", CAPACITY),
    ("good_gathers", "I", CAPACITY),
    ("bad_gathers", "I", CAPACITY),
    ("empty_gathers", "I", CAPACITY),
    ("rests", "I", CAPACITY),
    ("moves", "I", CAPACITY),
    ("paid", "I", CAPACITY),
    ("mutations", "I", CAPACITY),
    ("point_changes", "I", CAPACITY),
    ("additions", "I", CAPACITY),
    ("deletions", "I", CAPACITY),
    ("intake_sum", "i", CAPACITY),
    ("ref_pol", "B", CAPACITY),
    ("marker_bits", "B", CAPACITY),
    ("fb_bits", "B", CAPACITY),
    ("pol_bits", "B", CAPACITY),
    ("last", "B", CAPACITY * OBS_BYTES),
)
OVERLAY_LAYOUT: dict[str, tuple[int, int, str, int]] = {}
_off = W32_ROW_BYTES
for _name, _kind, _count in OVERLAY_FIELDS:
    _w = struct.calcsize("<" + _kind)
    OVERLAY_LAYOUT[_name] = (_off, _w, _kind, _count)
    _off += _w * _count
CANONICAL_BYTES = _off
OVERLAY_PERSIST_BYTES = CANONICAL_BYTES - W32_ROW_BYTES
OVERLAY_TOTAL_BYTES = OVERLAY_PERSIST_BYTES + SITES  # includes spoiled[1024] scratch

# W32 row offsets (exact match to full_evolution_v2.cu)
W32_HEADER_OFFSET = 0
W32_OCCUPANCY_OFFSET = 192
W32_RESOURCE_OFFSET = 2240
W32_POSITION_OFFSET = 23744
W32_ENERGY_OFFSET = 24768
W32_HEALTH_OFFSET = 25792
W32_AGE_OFFSET = 26816
W32_BIRTH_TICK_OFFSET = 27840
W32_ALIVE_OFFSET = 31936
W32_UID_OFFSET = 32000
W32_PARENT_A_OFFSET = 36096
W32_PARENT_B_OFFSET = 40192
W32_EXPRESSED_POLICY_OFFSET = 191744

CKPT_HDR_FMT = "<IQQ32s32s32sII"
CKPT_HDR_BYTES = struct.calcsize(CKPT_HDR_FMT)  # 124 bytes
CKPT_PREFIX_BYTES = len(CKPT_MAGIC) + CKPT_HDR_BYTES
CKPT_TOTAL_BYTES = CKPT_PREFIX_BYTES + CANONICAL_BYTES + 32

_REQUEST_KEYS = frozenset({
    "schema_version",
    "experimental_status",
    "erg_commissioned",
    "world_size",
    "rows",
    "init_rows",
    "arms",
    "origins",
    "field_seed",
    "schedule_seed",
    "schedule",
    "ecology",
    "horizon_ticks",
    "chunk_ticks",
    "resume_cursor",
    "dispatch_ticks",
    "batch_width",
    "backend",
    "workers",
    "sample_horizons",
    "sample_size",
    "wall_seconds",
})
_EXECUTION_KEYS = frozenset({
    "chunk_ticks",
    "resume_cursor",
    "dispatch_ticks",
    "batch_width",
    "backend",
    "workers",
    "sample_horizons",
    "sample_size",
    "wall_seconds",
})
_SCHEDULE_KEYS = frozenset({
    "mode", "switch_prob", "blank_prob", "dwell_range", "initial_polarity",
})
_ECOLOGY_KEYS = frozenset({
    "p_bad", "good_marker_p_bad", "cue_reliability", "uncertainty_mode",
    "block_ticks", "uptake_base", "movement_cost", "carrying_base",
    "carrying_variation", "growth_base", "growth_variation", "wdl_damage",
    "jungle_damage_threshold", "eed_loss_shift", "controller_cost",
    "mutation_prob_per_1024", "resize_prob_per_1024", "uninformative_mode",
})


def canonical_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode("utf-8")).hexdigest()


def _req_int(name: str, value: Any, low: int, high: int) -> int:
    if type(value) is not int or not (low <= value <= high):
        raise ValueError(f"{name} must be an integer in [{low}, {high}], got {value!r}")
    return value


def _req_prob(name: str, value: Any, low: float = 0.0, high: float = 1.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number in [{low}, {high}]")
    out = float(value)
    if not math.isfinite(out) or not (low <= out <= high):
        raise ValueError(f"{name} must be finite in [{low}, {high}], got {value!r}")
    return out


def prob_to_u32(prob: float) -> int:
    """Convert probability in [0, 1] to exact uint32 threshold (0=never, max=always)."""
    if prob <= 0.0:
        return 0
    if prob >= 1.0:
        return 0xFFFFFFFF
    return min(0xFFFFFFFE, max(1, int(round(prob * 4294967296.0))))


def arm_metadata(arm: str) -> dict[str, Any]:
    if arm not in ALL_ARMS:
        raise ValueError(f"unsupported arm {arm!r}; expected one of {ALL_ARMS}")
    diag = arm in DIAGNOSTIC_ARMS
    return {
        "arm": arm,
        "diagnostic_only": diag,
        "inside_evolving_population": not diag,
        "zero_external_tables": True,
    }


def make_request(
    *,
    origins: list[int],
    horizon_ticks: int,
    arms: list[str] | None = None,
    rows: int = MAX_ROWS,
    init_rows: int | None = None,
    field_seed: int = 104729,
    schedule_seed: int = 224737,
    schedule: dict[str, Any] | None = None,
    ecology: dict[str, Any] | None = None,
    chunk_ticks: int | None = None,
    resume_cursor: int = 0,
    dispatch_ticks: int = 64,
    batch_width: int = 32,
    backend: str = "cpu",
    workers: int = 1,
    sample_horizons: list[int] | None = None,
    sample_size: int = 8,
    wall_seconds: int = 600,
) -> dict[str, Any]:
    """Construct a validated ``eiel.sixrow_evolution.request.v1`` dict."""
    sched_cfg = {
        "mode": "unseen_irregular",
        "switch_prob": 0.04,
        "blank_prob": 0.08,
        "dwell_range": [16, 32],
        "initial_polarity": None,
    }
    if schedule:
        sched_cfg.update(schedule)
    eco_cfg = {
        "p_bad": 0.80,
        "good_marker_p_bad": 0.0,
        "cue_reliability": 1.0,
        "uncertainty_mode": "spatial",
        "block_ticks": 8,
        "uptake_base": 6,
        "movement_cost": 1,
        "carrying_base": 48,
        "carrying_variation": 15,
        "growth_base": 2,
        "growth_variation": 2,
        "wdl_damage": 1,
        "jungle_damage_threshold": 24,
        "eed_loss_shift": 5,
        "controller_cost": 1,
        "mutation_prob_per_1024": 8,
        "resize_prob_per_1024": 24,
        "uninformative_mode": "unrelated",
    }
    if ecology:
        eco_cfg.update(ecology)
    req = {
        "schema_version": SCHEMA_REQUEST,
        "experimental_status": "unqualified",
        "erg_commissioned": False,
        "world_size": 32,
        "rows": rows,
        "init_rows": min(2, rows) if init_rows is None else init_rows,
        "arms": list(EVOLVING_ARMS) if arms is None else list(arms),
        "origins": list(origins),
        "field_seed": field_seed,
        "schedule_seed": schedule_seed,
        "schedule": sched_cfg,
        "ecology": eco_cfg,
        "horizon_ticks": horizon_ticks,
        "chunk_ticks": horizon_ticks if chunk_ticks is None else chunk_ticks,
        "resume_cursor": resume_cursor,
        "dispatch_ticks": dispatch_ticks,
        "batch_width": batch_width,
        "backend": backend,
        "workers": workers,
        "sample_horizons": [0, horizon_ticks] if sample_horizons is None else list(sample_horizons),
        "sample_size": sample_size,
        "wall_seconds": wall_seconds,
    }
    return validate_request(req)


def validate_request(request: dict[str, Any]) -> dict[str, Any]:
    """Validate and return a defensive copy of ``eiel.sixrow_evolution.request.v1``."""
    if type(request) is not dict or set(request) != _REQUEST_KEYS:
        missing = sorted(_REQUEST_KEYS - set(request)) if type(request) is dict else []
        extra = sorted(set(request) - _REQUEST_KEYS) if type(request) is dict else []
        raise ValueError(f"invalid request keys (missing={missing}, extra={extra})")
    if request["schema_version"] != SCHEMA_REQUEST:
        raise ValueError(f"unsupported schema_version: {request['schema_version']!r}")
    if request["experimental_status"] != "unqualified":
        raise ValueError("experimental_status must remain 'unqualified'")
    if request["erg_commissioned"] is not False:
        raise ValueError("erg_commissioned must remain False")
    _req_int("world_size", request["world_size"], 32, 32)
    rows = _req_int("rows", request["rows"], MIN_ROWS, MAX_ROWS)
    init_rows = _req_int("init_rows", request["init_rows"], MIN_ROWS, rows)
    field_seed = _req_int("field_seed", request["field_seed"], 1, 2**31 - 1)
    schedule_seed = _req_int("schedule_seed", request["schedule_seed"], 1, 2**31 - 1)
    horizon_ticks = _req_int("horizon_ticks", request["horizon_ticks"], 1, 16384)
    chunk_ticks = _req_int("chunk_ticks", request["chunk_ticks"], 1, horizon_ticks)
    resume_cursor = _req_int("resume_cursor", request["resume_cursor"], 0, horizon_ticks)
    dispatch_ticks = _req_int("dispatch_ticks", request["dispatch_ticks"], 1, 512)
    batch_width = _req_int("batch_width", request["batch_width"], 1, 256)
    backend = request["backend"]
    if backend not in ("cpu", "cuda"):
        raise ValueError(f"unsupported backend {backend!r}")
    workers = _req_int("workers", request["workers"], 1, 16 if backend == "cpu" else 1)
    sample_size = _req_int("sample_size", request["sample_size"], 0, CAPACITY)
    wall_seconds = _req_int("wall_seconds", request["wall_seconds"], 1, 3600)

    arms = request["arms"]
    if (type(arms) is not list or not 1 <= len(arms) <= len(ALL_ARMS)
            or any(a not in ALL_ARMS for a in arms) or len(set(arms)) != len(arms)):
        raise ValueError(f"arms must be a nonempty list of distinct entries from {ALL_ARMS}")
    origins = request["origins"]
    if type(origins) is not list or not 1 <= len(origins) <= 1024:
        raise ValueError("origins must be a list of 1..1024 distinct positive ints")
    for o in origins:
        _req_int("origins[]", o, 1, 2**31 - 1)
    if len(set(origins)) != len(origins):
        raise ValueError("origins must be distinct")

    sample_horizons = request["sample_horizons"]
    if type(sample_horizons) is not list or len(sample_horizons) > 64:
        raise ValueError("sample_horizons must be a list of at most 64 ints")
    for h in sample_horizons:
        _req_int("sample_horizons[]", h, 0, horizon_ticks)
    if sample_horizons != sorted(set(sample_horizons)):
        raise ValueError("sample_horizons must be strictly increasing")

    sched = request["schedule"]
    if type(sched) is not dict or set(sched) != _SCHEDULE_KEYS:
        raise ValueError(f"schedule must have exact keys {sorted(_SCHEDULE_KEYS)}")
    if sched["mode"] not in SCHEDULE_MODES:
        raise ValueError(f"unsupported schedule.mode: {sched['mode']!r}")
    switch_prob = _req_prob("schedule.switch_prob", sched["switch_prob"])
    blank_prob = _req_prob("schedule.blank_prob", sched["blank_prob"])
    dwell = sched["dwell_range"]
    if type(dwell) is not list or len(dwell) != 2:
        raise ValueError("schedule.dwell_range must be a 2-element list of ints")
    dlo = _req_int("schedule.dwell_range[0]", dwell[0], 1, 4096)
    dhi = _req_int("schedule.dwell_range[1]", dwell[1], dlo, 4096)
    init_pol = sched["initial_polarity"]
    if init_pol is not None and (type(init_pol) is not int or init_pol not in (-1, 1)):
        raise ValueError("schedule.initial_polarity must be -1, 1, or None")

    eco = request["ecology"]
    if type(eco) is not dict or set(eco) != _ECOLOGY_KEYS:
        raise ValueError(f"ecology must have exact keys {sorted(_ECOLOGY_KEYS)}")
    p_bad = _req_prob("ecology.p_bad", eco["p_bad"])
    good_p_bad = _req_prob("ecology.good_marker_p_bad", eco["good_marker_p_bad"])
    cue_rel = _req_prob("ecology.cue_reliability", eco["cue_reliability"], low=0.5, high=1.0)
    if eco["uncertainty_mode"] not in UNCERTAINTY_MODES:
        raise ValueError(f"unsupported ecology.uncertainty_mode: {eco['uncertainty_mode']!r}")
    if eco["uninformative_mode"] not in UNINFORMATIVE_MODES:
        raise ValueError(f"unsupported ecology.uninformative_mode: {eco['uninformative_mode']!r}")

    return {
        "schema_version": SCHEMA_REQUEST,
        "experimental_status": "unqualified",
        "erg_commissioned": False,
        "world_size": 32,
        "rows": rows,
        "init_rows": init_rows,
        "arms": list(arms),
        "origins": list(origins),
        "field_seed": field_seed,
        "schedule_seed": schedule_seed,
        "schedule": {
            "mode": sched["mode"],
            "switch_prob": switch_prob,
            "blank_prob": blank_prob,
            "dwell_range": [dlo, dhi],
            "initial_polarity": init_pol,
        },
        "ecology": {
            "p_bad": p_bad,
            "good_marker_p_bad": good_p_bad,
            "cue_reliability": cue_rel,
            "uncertainty_mode": eco["uncertainty_mode"],
            "block_ticks": _req_int("ecology.block_ticks", eco["block_ticks"], 1, 256),
            "uptake_base": _req_int("ecology.uptake_base", eco["uptake_base"], 1, 32),
            "movement_cost": _req_int("ecology.movement_cost", eco["movement_cost"], 0, 16),
            "carrying_base": _req_int("ecology.carrying_base", eco["carrying_base"], 8, 512),
            "carrying_variation": _req_int("ecology.carrying_variation", eco["carrying_variation"], 0, 128),
            "growth_base": _req_int("ecology.growth_base", eco["growth_base"], 0, 32),
            "growth_variation": _req_int("ecology.growth_variation", eco["growth_variation"], 0, 32),
            "wdl_damage": _req_int("ecology.wdl_damage", eco["wdl_damage"], 0, 16),
            "jungle_damage_threshold": _req_int("ecology.jungle_damage_threshold", eco["jungle_damage_threshold"], 0, 128),
            "eed_loss_shift": _req_int("ecology.eed_loss_shift", eco["eed_loss_shift"], 1, 12),
            "controller_cost": _req_int("ecology.controller_cost", eco["controller_cost"], 0, 128),
            "mutation_prob_per_1024": _req_int("ecology.mutation_prob_per_1024", eco["mutation_prob_per_1024"], 0, 1024),
            "resize_prob_per_1024": _req_int("ecology.resize_prob_per_1024", eco["resize_prob_per_1024"], 0, 256),
            "uninformative_mode": eco["uninformative_mode"],
        },
        "horizon_ticks": horizon_ticks,
        "chunk_ticks": chunk_ticks,
        "resume_cursor": resume_cursor,
        "dispatch_ticks": dispatch_ticks,
        "batch_width": batch_width,
        "backend": backend,
        "workers": workers,
        "sample_horizons": list(sample_horizons),
        "sample_size": sample_size,
        "wall_seconds": wall_seconds,
    }


def semantic_sha256(request: dict[str, Any]) -> str:
    spec = validate_request(request)
    return canonical_digest({k: v for k, v in spec.items() if k not in _EXECUTION_KEYS})


def execution_sha256(request: dict[str, Any]) -> str:
    return canonical_digest(validate_request(request))


def assignment_sha256(request: dict[str, Any], origin: int, arm: str) -> str:
    spec = validate_request(request)
    _req_int("origin", origin, 1, 2**31 - 1)
    if arm not in ALL_ARMS:
        raise ValueError(f"unsupported arm: {arm!r}")
    base = {
        k: v for k, v in spec.items()
        if k not in _EXECUTION_KEYS and k not in ("origins", "arms")
    }
    return canonical_digest({"model": base, "origin": origin, "arm": arm})


def pack_config(request: dict[str, Any], origin: int, arm: str) -> bytes:
    """Pack exact 124-byte little-endian ``sixrow::Config`` for native engines."""
    spec = validate_request(request)
    _req_int("origin", origin, 1, 2**31 - 1)
    if arm not in ALL_ARMS:
        raise ValueError(f"unsupported arm: {arm!r}")
    sc = spec["schedule"]
    ec = spec["ecology"]
    init_pol_code = 0 if sc["initial_polarity"] is None else (1 if sc["initial_polarity"] == 1 else 2)
    bad_rank_count = int(round(ec["p_bad"] * 512.0))
    good_bad_rank_count = int(round(ec["good_marker_p_bad"] * 512.0))
    return struct.pack(
        CONFIG_FMT,
        origin,
        spec["field_seed"],
        spec["schedule_seed"],
        ALL_ARMS.index(arm),
        spec["rows"],
        spec["init_rows"],
        ec["controller_cost"],
        SCHEDULE_MODES.index(sc["mode"]),
        prob_to_u32(sc["switch_prob"]),
        prob_to_u32(sc["blank_prob"]),
        sc["dwell_range"][0],
        sc["dwell_range"][1],
        init_pol_code,
        bad_rank_count,
        good_bad_rank_count,
        prob_to_u32(ec["cue_reliability"]),
        UNCERTAINTY_MODES.index(ec["uncertainty_mode"]),
        ec["block_ticks"],
        ec["uptake_base"],
        ec["movement_cost"],
        ec["carrying_base"],
        ec["carrying_variation"],
        ec["growth_base"],
        ec["growth_variation"],
        ec["mutation_prob_per_1024"],
        ec["resize_prob_per_1024"],
        UNINFORMATIVE_MODES.index(ec["uninformative_mode"]),
        ec["wdl_damage"],
        ec["jungle_damage_threshold"],
        ec["eed_loss_shift"],
        spec["horizon_ticks"],
    )


def source_files() -> list[Path]:
    return sorted([
        *(HERE / f for f in ("__init__.py", "contract.py", "sixrow_engine.hpp", "host.cpp", "device.cu", "runner.py")),
        *(CUDA_SHARED_DIR / f for f in ("genes.hpp", "protocol.hpp", "reference.cpp")),
        NATIVE_DIR / "full_evolution_v2.cu",
        NATIVE_DIR / "serial_host_v1.hpp",
    ])


def _file_sha256(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or symlinked source input: {path.name}")
    return sha256(path.read_bytes()).hexdigest()


def verify_pinned_w32() -> None:
    if _file_sha256(NATIVE_DIR / "full_evolution_v2.cu") != W32_PIN:
        raise ValueError("unreviewed W32 full_evolution_v2.cu revision")
    if _file_sha256(NATIVE_DIR / "serial_host_v1.hpp") != SERIAL_HOST_PIN:
        raise ValueError("unreviewed W32 serial_host_v1.hpp revision")


def source_sha256() -> str:
    verify_pinned_w32()
    return canonical_digest({str(p.relative_to(REPO)): _file_sha256(p) for p in source_files()})


def verify_state_invariants(state: bytes, *, expected_config: bytes | None = None,
                            horizon_ticks: int | None = None,
                            expected_next_tick: int | None = None) -> dict[str, Any]:
    """Fail-closed invariant check on canonical little-endian state bytes."""
    if len(state) != CANONICAL_BYTES:
        raise ValueError(f"invalid canonical state size {len(state)} != {CANONICAL_BYTES}")
    header = struct.unpack_from("<24Q", state, W32_HEADER_OFFSET)
    next_tick = header[1]
    next_uid = header[2]
    active = header[3]
    status = header[4]
    completed = header[5]
    births = header[15]
    deaths = header[16]
    if status != 0:
        raise ValueError(f"kernel error status={status}")
    if next_tick != completed:
        raise ValueError(f"physical clock mismatch next_tick={next_tick} != completed={completed}")
    if active + deaths != 256 + births or next_uid != 257 + births:
        raise ValueError("population conservation or UID monotonicity violation")
    if expected_next_tick is not None and next_tick != expected_next_tick:
        raise ValueError(f"cursor mismatch next_tick={next_tick} != expected={expected_next_tick}")

    cfg_off = OVERLAY_LAYOUT["config"][0]
    cfg_bytes = state[cfg_off:cfg_off + CONFIG_BYTES]
    if expected_config is not None and cfg_bytes != expected_config:
        raise ValueError("checkpoint config mismatch against requested assignment")
    cfg = struct.unpack(CONFIG_FMT, cfg_bytes)
    cfg_map = dict(zip(CONFIG_FIELDS, cfg))
    if not (MIN_ROWS <= cfg_map["max_rows"] <= MAX_ROWS):
        raise ValueError(f"checkpoint max_rows={cfg_map['max_rows']} violates 1 <= rows <= 6")
    if not (MIN_ROWS <= cfg_map["init_rows"] <= cfg_map["max_rows"]):
        raise ValueError("checkpoint init_rows violates 1 <= init_rows <= max_rows")
    if horizon_ticks is not None and cfg_map["horizon_ticks"] != horizon_ticks:
        raise ValueError(
            f"checkpoint horizon_ticks={cfg_map['horizon_ticks']} != expected={horizon_ticks}"
        )
    if next_tick > cfg_map["horizon_ticks"]:
        raise ValueError("checkpoint cursor exceeds immutable horizon_ticks")
    if active > 0 and expected_next_tick is not None and next_tick != expected_next_tick:
        raise ValueError("living checkpoint cursor mismatch")

    sched_off = OVERLAY_LAYOUT["sched"][0]
    polarity, _ns, _di, blank_now, switched_now, initialized = struct.unpack_from(SCHED_FMT, state, sched_off)
    if polarity not in (-1, 1) and initialized != 0:
        raise ValueError(f"invalid schedule polarity={polarity}")
    if blank_now not in (0, 1) or switched_now not in (0, 1) or initialized not in (0, 1):
        raise ValueError("invalid schedule flags")

    # Enforce strict <= max_rows <= 6 representation and zero adaptive state on evolving arms.
    alive_words = struct.unpack_from("<16I", state, W32_ALIVE_OFFSET)
    genes_off = OVERLAY_LAYOUT["genes"][0]
    net_off = OVERLAY_LAYOUT["net"][0]
    ref_off = OVERLAY_LAYOUT["ref_pol"][0]
    is_adaptive = cfg_map["arm"] == ALL_ARMS.index("adaptive")
    live_count = 0
    for slot in range(CAPACITY):
        if not is_adaptive and state[ref_off + slot] != 0:
            raise ValueError(f"evolving arm slot {slot} has nonzero diagnostic ref_pol")
        if not ((alive_words[slot >> 5] >> (slot & 31)) & 1):
            continue
        live_count += 1
        g0 = genes_off + slot * GENES_BYTES
        size0 = state[g0 + 90]
        size1 = state[g0 + STRAND_BYTES + 90]
        if size0 > cfg_map["max_rows"] or size1 > cfg_map["max_rows"]:
            raise ValueError(f"slot {slot} strand size ({size0},{size1}) exceeds max_rows={cfg_map['max_rows']}")
        net_width = state[net_off + slot * NET_BYTES + 87]
        if net_width != max(size0, size1) or net_width > MAX_ROWS:
            raise ValueError(f"slot {slot} net width {net_width} mismatch")
    if live_count != active:
        raise ValueError(f"alive bitmap count {live_count} != header active {active}")
    return {"next_tick": next_tick, "active": active, "horizon_ticks": cfg_map["horizon_ticks"], "config": cfg_map}


def seal_checkpoint(
    state: bytes,
    *,
    source_digest: str,
    assignment_digest: str,
    horizon_ticks: int,
    next_tick: int,
    config_bytes: bytes,
) -> bytes:
    """Seal canonical state into ``DUET_SIXROW_CKPT_V1`` bytes."""
    if len(config_bytes) != CONFIG_BYTES:
        raise ValueError(f"config_bytes must be {CONFIG_BYTES} bytes")
    verify_state_invariants(
        state,
        expected_config=config_bytes,
        horizon_ticks=horizon_ticks,
        expected_next_tick=next_tick,
    )
    src = bytes.fromhex(source_digest)
    asg = bytes.fromhex(assignment_digest)
    if len(src) != 32 or len(asg) != 32:
        raise ValueError("source_digest and assignment_digest must be 64-char hex SHA-256")
    cfg_dig = sha256(config_bytes).digest()
    hdr = struct.pack(
        CKPT_HDR_FMT,
        CKPT_VERSION,
        horizon_ticks,
        next_tick,
        src,
        asg,
        cfg_dig,
        CANONICAL_BYTES,
        CONFIG_BYTES,
    )
    body = CKPT_MAGIC + hdr + state
    return body + sha256(body).digest()


def restore_checkpoint(
    blob: bytes,
    *,
    source_digest: str,
    assignment_digest: str,
    horizon_ticks: int,
    config_bytes: bytes,
    expected_next_tick: int | None = None,
) -> tuple[bytes, int]:
    """Fail-closed restore of ``DUET_SIXROW_CKPT_V1`` bytes -> ``(state, next_tick)``."""
    if type(blob) is not (bytes) and not isinstance(blob, (bytes, bytearray)):
        raise ValueError("checkpoint blob must be bytes")
    raw = bytes(blob)
    if len(raw) != CKPT_TOTAL_BYTES:
        raise ValueError(f"truncated or oversized checkpoint ({len(raw)} != {CKPT_TOTAL_BYTES})")
    if not raw.startswith(CKPT_MAGIC):
        raise ValueError("invalid checkpoint magic")
    if sha256(raw[:-32]).digest() != raw[-32:]:
        raise ValueError("checkpoint SHA-256 checksum mismatch")
    version, h_ticks, next_tick, src, asg, cfg_dig, payload_len, cfg_len = struct.unpack_from(
        CKPT_HDR_FMT, raw, len(CKPT_MAGIC)
    )
    if version != CKPT_VERSION:
        raise ValueError(f"unsupported checkpoint version {version} != {CKPT_VERSION}")
    if payload_len != CANONICAL_BYTES or cfg_len != CONFIG_BYTES:
        raise ValueError("checkpoint payload/config size mismatch")
    if src != bytes.fromhex(source_digest):
        raise ValueError("checkpoint source_digest mismatch")
    if asg != bytes.fromhex(assignment_digest):
        raise ValueError("checkpoint assignment_digest mismatch")
    if h_ticks != horizon_ticks:
        raise ValueError(f"checkpoint horizon_ticks={h_ticks} != expected={horizon_ticks}")
    if len(config_bytes) != CONFIG_BYTES or cfg_dig != sha256(config_bytes).digest():
        raise ValueError("checkpoint config_digest mismatch")
    if expected_next_tick is not None and next_tick != expected_next_tick:
        raise ValueError(f"checkpoint next_tick={next_tick} != expected={expected_next_tick}")
    state = raw[CKPT_PREFIX_BYTES:-32]
    verify_state_invariants(
        state,
        expected_config=config_bytes,
        horizon_ticks=horizon_ticks,
        expected_next_tick=next_tick,
    )
    return state, int(next_tick)


def compare_states(expected: bytes, actual: bytes, tick: int, label: str = "compare") -> None:
    """Locate the exact first differing canonical field and slot."""
    if expected == actual:
        return
    if len(expected) != CANONICAL_BYTES or len(actual) != CANONICAL_BYTES:
        raise ValueError(f"{label}: canonical size mismatch")
    if expected[:W32_ROW_BYTES] != actual[:W32_ROW_BYTES]:
        idx = next(i for i in range(W32_ROW_BYTES) if expected[i] != actual[i])
        raise ValueError(f"{label}: tick={tick} W32 row mismatch at byte {idx} ({expected[idx]} vs {actual[idx]})")
    for name, (start, width, kind, count) in OVERLAY_LAYOUT.items():
        end = start + width * count
        if expected[start:end] != actual[start:end]:
            idx = next(i for i in range(start, end) if expected[i] != actual[i])
            elem = (idx - start) // width
            off = start + elem * width
            va = struct.unpack_from("<" + kind, expected, off)[0]
            vb = struct.unpack_from("<" + kind, actual, off)[0]
            raise ValueError(f"{label}: tick={tick} field={name}[{elem}] expected={va} actual={vb}")
