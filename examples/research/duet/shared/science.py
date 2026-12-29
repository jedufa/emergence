"""Small, closed D2 science request. No commands, paths or executable payloads."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
SCHEMA = "EIEL_DUET_D2_REQUEST_V1"
ARMS = ("active", "masked", "inactive", "uninformative", "adaptive", "baseline")
# Checkpoint/audit and scheduling choices cannot affect physical decisions.
EXECUTION = {"backend", "batch_size", "dispatch_ticks", "workers", "wall_seconds",
             "trace", "checkpoint_ticks"}
SCIENCE = {"schema_version", "world_size", "states", "arms", "cost", "d4",
           "gap_ticks", "origins", "field", "total_ticks"}
DISK_BYTES = 1024**3
CUDA_BYTES = 1024**3


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def validate(request: dict) -> dict:
    if type(request) is not dict or set(request) != EXECUTION | SCIENCE:
        raise ValueError("Expected the exact D2 scientific and execution fields")
    if request["schema_version"] != SCHEMA or request["backend"] not in ("cpu", "cuda"):
        raise ValueError("Unsupported D2 request version or backend")

    def integer(name, value, low, high):
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{name} requires integers in [{low}, {high}]")

    for name, low, high in (
        ("world_size", 32, 32), ("states", 2, 8), ("cost", 0, 8),
        ("field", 1, 2**31 - 1), ("total_ticks", 1, 2048), ("batch_size", 1, 32),
        ("dispatch_ticks", 1, 64), ("workers", 1, 4 if request["backend"] == "cpu" else 1),
        ("wall_seconds", 1, 600),
    ):
        integer(name, request[name], low, high)
    if request["states"] not in (2, 4, 8):
        raise ValueError("Unsupported state count")
    for flag in ("d4", "trace"):
        if type(request[flag]) is not bool:
            raise ValueError(f"{flag} must be boolean")
    for name, low, high, count in (
        ("origins", 1, 2**31 - 1, 64), ("gap_ticks", 1, 256, 16),
        ("checkpoint_ticks", 1, request["total_ticks"] - 1, 32),
    ):
        values = request[name]
        if type(values) is not list or len(values) > count or (name != "checkpoint_ticks" and not values):
            raise ValueError(f"Invalid {name} list length")
        for value in values:
            integer(name, value, low, high)
    points = request["checkpoint_ticks"]
    if points != sorted(set(points)):
        raise ValueError("Checkpoint ticks must be strictly increasing")
    arms = request["arms"]
    if (type(arms) is not list or not 1 <= len(arms) <= len(ARMS)
            or any(a not in ARMS for a in arms) or len(set(arms)) != len(arms)):
        raise ValueError("Expected a nonempty list of distinct supported arms")
    if len(set(request["origins"])) != len(request["origins"]):
        raise ValueError("Origins must be distinct")
    worlds = len(arms) * len(request["origins"])
    if request["trace"] and request["total_ticks"] * worlds > 2048:
        raise ValueError("Trace budget is 2048 world-ticks")
    # The canonical Markdown reader admits at most 1 MiB, including the
    # cleanup receipt. A trace is already limited to 2048 world-ticks.
    if not request["trace"] and worlds * len(points) > 8192:
        raise ValueError("Compact report budget is 8192 world-checkpoint pairs")
    return {k: v.copy() if isinstance(v, list) else v for k, v in request.items()}


def semantic_sha256(request: dict) -> str:
    value = validate(request)
    return digest({key: value[key] for key in SCIENCE})


def execution_sha256(request: dict) -> str:
    return digest(validate(request))


def source_files() -> list[Path]:
    cuda = HERE.parent / "experience/cuda"
    native = REPO / "engine/perf/cuda_full_evolution_v2/native"
    return sorted([
        *[p for p in HERE.iterdir() if p.suffix in (".hpp", ".cpp", ".cu", ".py", ".json")
          and not p.name.startswith("test_")],
        *(cuda / f for f in ("genes.hpp", "protocol.hpp", "overlay.hpp", "reference.cpp", "backend.py")),
        native / "full_evolution_v2.cu", native / "serial_host_v1.hpp",
        *(HERE.parent / "eimf" / f for f in ("d2.py", "__init__.py", "evidence.py",
                                             "profile.py", "protocol.py", "records.py")),
    ])


def file_digest(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or symbolic D2 input")
    return sha256(path.read_bytes()).hexdigest()


def source_sha256() -> str:
    return digest({str(p.relative_to(REPO)): file_digest(p) for p in source_files()})


def inspect_request(request: dict, *, plan=False) -> dict:
    from engine.campaigns.registry import DUET_D2_PROFILES

    spec = validate(request)
    receipt = dict(ok=True, status="VALIDATED", request_sha256=execution_sha256(spec),
                   semantic_sha256=semantic_sha256(spec), execution_sha256=execution_sha256(spec),
                   route_id=DUET_D2_PROFILES[spec["backend"]], source_sha256=source_sha256(),
                   assignments=len(spec["origins"]) * len(spec["arms"]),
                   execution_started=False, qualification_status="UNQUALIFIED")
    if plan:
        from .provider import compile_plan
        compiled = compile_plan(spec, HERE / "preview")
        receipt.update(status="PLANNED", plan=compiled)
    return receipt


def run(request: dict, *, resume_root=None, on_start=None) -> dict:
    """Reserve and run exactly one explicit backend through Launchpad."""
    from .provider import launch

    return launch(validate(request), resume_root=resume_root, on_start=on_start)
