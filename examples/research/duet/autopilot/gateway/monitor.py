"""Bounded read-only Resource Manager projection for approved local campaigns."""
import csv
import io
import json
import math
import os
from pathlib import Path
import subprocess
import time

from tools import resource_monitor as manager
from . import history, observe, panel, wire

PROGRESS = ("completed", "total", "batches", "in_flight", "logical_world_ticks",
            "physical_world_ticks", "logical_world_ticks_per_second",
            "physical_world_ticks_per_second", "world_ticks_per_second",
            "batch_seconds", "remaining_seconds")


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def native_status(folder, process_id, *, after_exit=False, expected_manifest=None):
    """Project status without forwarding diagnostics or filesystem information."""
    try:
        with observe.directory(None, str(folder)) as root:
            data = json.loads(observe.bounded(root, "status.json", 32768))
            if not isinstance(data, dict):
                return None
            try:
                with observe.directory(root, "inputs") as inputs:
                    manifest = json.loads(observe.bounded(inputs, "manifest.json", 32768))
            except (OSError, ValueError):
                manifest = {}
    except (OSError, ValueError):
        return None
    status_hash = data.get("manifest")
    digest = status_hash if isinstance(status_hash, str) and observe.DIGEST.fullmatch(status_hash) else None
    state = str(data.get("state", "unknown"))[:32]
    if after_exit:
        if digest is None or digest != expected_manifest:
            return None
        if state not in {"paused", "failed", "interrupted", "complete"}:
            return None
    progress = {key: number(data.get(key)) for key in PROGRESS}
    checkpoint = dict(kind="committed_batch_prefix", completed_rows=progress["completed"],
                      committed_batches=progress["batches"], resumable_unit="batch", verified=False)
    timestamp = number(data.get("updated"))
    observed_at = panel.utc(timestamp) if timestamp is not None and timestamp < 253402300800 else None
    obs = dict(id=history.campaign_id(folder), process_id=process_id, state=state,
               observed_at=observed_at, progress=progress, recent_checkpoint=checkpoint,
               semantics="Reported native status; scientific audit required.")
    return obs, dict(manifest if isinstance(manifest, dict) else {}, _folder=str(folder), _status_digest=digest)


def stopped_statuses(policy, known, active):
    roots = [Path(p) for p in policy.get("monitor_roots", ())]
    for identifier, location, digest in known:
        folder = Path(location)
        if (identifier in active or folder.resolve() != folder
                or not any(folder.is_relative_to(root) for root in roots)):
            continue
        result = native_status(folder, None, after_exit=True, expected_manifest=digest)
        if result is not None and result[0]["id"] == identifier:
            yield result


def sample(policy, now=None, identities=None):
    now = time.time() if now is None else now
    gpu = manager.collect_gpu()
    extras = {}
    power = manager._run_command(["nvidia-smi", "--query-gpu=uuid,power.draw,power.limit",
                                   "--format=csv,noheader,nounits"], runner=subprocess.run, timeout_s=2)
    if power is not None and power.returncode == 0:
        for row in csv.reader(io.StringIO(power.stdout)):
            if len(row) == 3:
                extras[row[0].strip()] = [manager._parse_float(v) for v in row[1:]]
    devices = []
    device_ids = {}
    for item in gpu["gpus"][:16]:
        identifier = "gpu-" + str(item["index"])
        device_ids[item.get("uuid")] = identifier
        watts, limit = extras.get(item.get("uuid"), [None, None])
        devices.append(dict(id=identifier, model=item["model"],
                            utilization_percent=number(item["utilization_percent"]),
                            temperature_c=number(item["temperature_c"]), power_watts=number(watts),
                            power_limit_watts=number(limit), vram_used_bytes=item["vram_used_bytes"],
                            vram_free_bytes=item["vram_free_bytes"], vram_total_bytes=item["vram_total_bytes"]))
    roots = [Path(p).resolve() for p in policy.get("monitor_roots", [])[:16]]
    config = manager.MonitorConfig(repo_root=Path(__file__).resolve().parents[5])
    boot = manager._boot_time_seconds(config.proc_root)
    processes, campaigns, seen = [], [], set()
    for item in gpu["processes"][:128]:
        pid = item["pid"]
        proc = Path("/proc") / str(pid)
        start = manager._process_start_seconds(proc, config.proc_root, boot)
        identifier = "process-" + wire.sha(wire.encode([pid, start]))[:20]
        processes.append(dict(id=identifier, gpu_id=device_ids.get(item.get("gpu_uuid")),
                              name=Path(item["process_name"]).name[:80], vram_used_bytes=item["vram_used_bytes"],
                              elapsed_seconds=number(now - start) if start is not None else None))
        try:
            executable = Path(os.readlink(proc / "exe")).resolve()
            command = (proc / "cmdline").read_bytes()[:4096].decode("utf-8").split("\0")
            candidates = [executable.parent]
            for i, arg in enumerate(command[:-1]):
                if arg in {"--root", "--run-root"}:
                    candidates.append(Path(command[i + 1]).resolve())
            for candidate in candidates:
                for folder in (candidate, *list(candidate.parents)[:10]):
                    if folder in seen or not any(folder.is_relative_to(root) for root in roots):
                        continue
                    found = native_status(folder, identifier)
                    if found is None:
                        continue
                    seen.add(folder)
                    observation, manifest = found
                    if identities is not None:
                        identities[observation["id"]] = manifest
                    campaigns.append(observation)
                    if len(campaigns) >= 16:
                        break
        except (OSError, ValueError, UnicodeError):
            continue
    return dict(observed_at=panel.utc(now), available=gpu["available"], devices=devices,
                processes=processes, process_scope="CUDA compute processes, including local and unmanaged jobs",
                process_query_complete=gpu["process_query_complete"],
                processes_truncated=len(gpu["processes"]) > 128,
                campaigns=campaigns[:16], findings=[],
                limitations=["Graphics-only processes are outside the Resource Manager compute-process query.",
                             "Campaign discovery is restricted to owner-approved roots.",
                             "Scientific findings are available through approved job summaries and imported observations."])
