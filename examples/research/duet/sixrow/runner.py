"""Durable <=6-row native CPU/CUDA runner and stratified descendant exporter.

Builds the pinned unmodified W32 kernel inside a disposable ``/tmp`` scratch
directory, removes all temporary build artifacts on exit (keeping ``/`` clean),
caches compiled ``.so`` libraries only inside explicit caller-managed temp
workspaces during a single campaign, and enforces fail-closed checkpoint
verification and ``<= 6`` computational rows.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes as ct
from hashlib import sha256
import itertools
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

from . import contract as cp

CLOCK = time.perf_counter
CXX = "g++-13"
FLAGS = ["-O3", "-fPIC", "-fno-strict-aliasing"]


def _splice_w32(work: Path) -> None:
    """Specialize the pinned unmodified W32 kernel into disposable build scratch."""
    cp.verify_pinned_w32()
    source = (cp.NATIVE_DIR / "full_evolution_v2.cu").read_text(encoding="utf-8")

    def splice(start: str, stop: str | None, replacement: str) -> None:
        nonlocal source
        if source.count(start) != 1:
            raise ValueError(f"W32 anchor changed or ambiguous: {start!r} (count={source.count(start)})")
        left = source.index(start)
        right = source.index(stop, left + len(start)) if stop else left + len(start)
        source = source[:left] + replacement + source[right:]

    # 1. Include our <=6-row overlay instead of the historical experience overlay.
    splice(
        "../../../../examples/research/duet/experience/cuda/overlay.hpp",
        None,
        "sixrow_engine.hpp",
    )
    # 2. Extend controller_action to accept optional cue override + feature/logit capture.
    splice(
        "#if defined(EIEL_W32_SERIAL_HOST) || defined(EIEL_W32_DUET)\n"
        "    , const int* action_adjustments = nullptr\n"
        "#endif",
        None,
        "#if defined(EIEL_W32_SERIAL_HOST) || defined(EIEL_W32_DUET)\n"
        "    , const int* action_adjustments = nullptr\n"
        "    , const int cue_override = -128\n"
        "    , std::int8_t* out_features = nullptr\n"
        "    , int* out_logits = nullptr\n"
        "#endif",
    )
    splice(
        "features[8] = clamp_i8(static_cast<int>(scent[site]) / 4 - 16);",
        None,
        "features[8] = (cue_override != -128)\n"
        "        ? clamp_i8(16 * cue_override)\n"
        "        : clamp_i8(static_cast<int>(scent[site]) / 4 - 16);",
    )
    splice(
        "        if (action == 5) score += gather_offset;\n"
        "#if defined(EIEL_W32_SERIAL_HOST) || defined(EIEL_W32_DUET)\n"
        "        // Add finite inputs before the ordinary score comparison and ties.\n"
        "        if (action_adjustments) score += action_adjustments[action];\n"
        "#endif",
        None,
        "        if (action == 5) score += gather_offset;\n"
        "#if defined(EIEL_W32_SERIAL_HOST) || defined(EIEL_W32_DUET)\n"
        "        if (action_adjustments) score += action_adjustments[action];\n"
        "        if (out_logits) out_logits[action] = score;\n"
        "#endif",
    )
    splice(
        "    int ties = 0;\n    int selected = 0;",
        None,
        "#if defined(EIEL_W32_SERIAL_HOST) || defined(EIEL_W32_DUET)\n"
        "    if (out_features) for (int f = 0; f < kFeatures; ++f) out_features[f] = features[f];\n"
        "#endif\n"
        "    int ties = 0;\n    int selected = 0;",
    )
    # 3. Pass science_world_control into advance_reference_kernel for CPU/CUDA parity.
    splice(
        "#ifdef EIEL_W32_DUET\n"
        "    , duet::Overlay* studies = nullptr\n"
        "#elif defined(EIEL_W32_WEEK)",
        None,
        "#ifdef EIEL_W32_DUET\n"
        "    , duet::Overlay* studies = nullptr\n"
        "    , const std::int64_t* science_world_control = nullptr\n"
        "#elif defined(EIEL_W32_WEEK)",
    )
    splice(
        "        for (int site = 0; site < kSites; ++site) {\n"
        "            (void)update_site(\n"
        "                row, site, tick, tick_rng_key, capability_mask, nullptr, false",
        None,
        "#ifdef EIEL_W32_DUET\n"
        "        duet::schedule_advance(*study, tick);\n"
        "#endif\n"
        "        for (int site = 0; site < kSites; ++site) {\n"
        "            (void)update_site(\n"
        "                row, site, tick, tick_rng_key, capability_mask, "
        "science_world_control, false",
    )
    splice(
        "action = controller_action(row, slot, capability_mask, tick_rng_key\n",
        "#ifdef EIEL_W32_WEEK\n                week_action",
        "action = duet::decide(*study, row, slot, tick_rng_key, capability_mask, tick);\n",
    )
    splice(
        "                (void)apply_agent_effects(\n"
        "                    row, slot, (slot_plan[slot] >> 16) & 0xff,\n"
        "                    capability_mask, nullptr, false, world_events,",
        None,
        "                (void)apply_agent_effects(\n"
        "                    row, slot, (slot_plan[slot] >> 16) & 0xff,\n"
        "                    capability_mask, science_world_control, false, world_events,",
    )
    splice(
        "        if (header[kStatus] != 0u) {\n            return;\n        }\n        finalize_tick(row);",
        None,
        "        if (header[kStatus] != 0u) {\n            return;\n        }\n"
        "#ifdef EIEL_W32_DUET\n"
        "        for (int slot = 0; slot < kCapacity; ++slot)\n"
        "            duet::remember(*study, row, slot);\n"
        "#endif\n"
        "        finalize_tick(row);",
    )
    # 4. Specialize advance_optimized_kernel cleanly without shared bill pool.
    splice("    __shared__ int bills[kWarpsPerBlock];\n", None, "")
    splice(
        "        __syncthreads();\n        int owed = 0;\n#endif",
        None,
        "        __syncthreads();\n"
        "        if (threadIdx.x == 0) duet::schedule_advance(*study, tick);\n"
        "        __syncthreads();\n#endif",
    )
    splice(
        "int scores[kActions];\n                duet::scores",
        "#elif defined(EIEL_W32_WEEK)",
        "action = duet::decide(*study, row, slot, site_tick_rng_key, capability_mask, tick);\n",
    )
    splice(
        "#ifdef EIEL_W32_DUET\n        if (developing) {\n            for (int d = kWarpSize",
        "        for (int site = static_cast<int>(threadIdx.x); site < kSites; site += kThreads) {",
        "        __syncthreads();\n",
    )
    # Note: keep duet::remember(*study, row, slot) in advance_optimized_kernel verbatim for native_energy!
    (work / "full_evolution_v2.cu").write_text(source, encoding="utf-8")
    (work / "serial_host_v1.hpp").write_bytes((cp.NATIVE_DIR / "serial_host_v1.hpp").read_bytes())


def build_library(work: Path, cuda: bool, timeout: float = 180.0) -> Path:
    """Compile host (and optional CUDA sm_75) shared library inside ``work``."""
    _splice_w32(work)
    target = work / ("sixrow_cuda.so" if cuda else "sixrow_cpu.so")
    start = CLOCK()

    def run_stage(cmd: list[str]) -> None:
        rem = timeout - (CLOCK() - start)
        if rem <= 0:
            raise TimeoutError("sixrow build budget expired")
        res = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=rem)
        if res.returncode != 0:
            raise RuntimeError(f"build failed ({' '.join(cmd[:3])}):\n{res.stdout}\n{res.stderr}")

    includes = ["-I", str(work), "-I", str(cp.HERE)]
    run_stage([CXX, "-std=c++20", *FLAGS, "-c", str(cp.CUDA_SHARED_DIR / "reference.cpp")])
    run_stage([CXX, "-std=c++20", *FLAGS, *includes, "-c", str(cp.HERE / "host.cpp")])
    if cuda:
        run_stage([
            "nvcc", "-ccbin", CXX, "-std=c++17", "-O3", "-arch=sm_75",
            "--extended-lambda", "--expt-relaxed-constexpr",
            "-Xcompiler=-fPIC,-fno-strict-aliasing", "-shared", *includes,
            str(cp.HERE / "device.cu"), "reference.o", "host.o", "-o", str(target),
        ])
    else:
        run_stage([CXX, "-shared", "reference.o", "host.o", "-o", str(target)])
    return target


def _load_lib(path: Path, cuda: bool) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    ptr, num = ct.c_void_p, ct.c_int
    lib.founders.argtypes = [ptr, ptr]
    lib.founders.restype = num
    lib.serial.argtypes = [ptr, ptr, num]
    lib.serial.restype = num
    lib.serial_ex.argtypes = [ptr, ptr, num, num]
    lib.serial_ex.restype = num
    lib.preview_schedule.argtypes = [ptr, num, ptr, ptr, ptr, ptr]
    lib.preview_schedule.restype = num
    lib.eval_native_control.argtypes = [
        ptr, num, ptr, num, num, ptr, ptr, num, num, num, ptr, ct.c_uint32,
        ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr,
    ]
    lib.eval_native_control.restype = num
    lib.abi_overlay_bytes.argtypes = []
    lib.abi_overlay_bytes.restype = ct.c_uint64
    lib.abi_config_bytes.argtypes = []
    lib.abi_config_bytes.restype = ct.c_uint64
    if lib.abi_overlay_bytes() != cp.OVERLAY_TOTAL_BYTES:
        raise RuntimeError(
            f"Overlay ABI mismatch: lib={lib.abi_overlay_bytes()} != contract={cp.OVERLAY_TOTAL_BYTES}"
        )
    if lib.abi_config_bytes() != cp.CONFIG_BYTES:
        raise RuntimeError(
            f"Config ABI mismatch: lib={lib.abi_config_bytes()} != contract={cp.CONFIG_BYTES}"
        )
    if cuda:
        lib.allocate.argtypes = [ct.POINTER(ptr), num]
        lib.allocate.restype = ct.c_char_p
        lib.advance.argtypes = [ptr, num, ptr, ptr, num, num, ct.c_bool, ct.POINTER(ct.c_float)]
        lib.advance.restype = ct.c_char_p
        lib.advance_ex.argtypes = [ptr, num, ptr, ptr, num, num, ct.c_bool, ct.c_bool, ct.POINTER(ct.c_float)]
        lib.advance_ex.restype = ct.c_char_p
        lib.release.argtypes = [ptr]
        lib.release.restype = None
    return lib


@contextmanager
def _device_ctx(lib: ct.CDLL, n: int, cuda: bool):
    handle = ct.c_void_p()
    try:
        if cuda:
            err = lib.allocate(ct.byref(handle), n)
            if err:
                raise RuntimeError("sixrow CUDA allocate: " + err.decode())
        yield handle
    finally:
        if handle:
            lib.release(handle)


@contextmanager
def _compiled_session(cuda: bool, timeout: float = 180.0):
    with tempfile.TemporaryDirectory(prefix="eiel_sixrow_build_", dir="/tmp") as tmp:
        so = build_library(Path(tmp), cuda, timeout=timeout)
        yield _load_lib(so, cuda), sha256(so.read_bytes()).hexdigest(), str(tmp)


class _BatchBuffers:
    def __init__(self, configs: list[bytes]):
        n = len(configs)
        self.rows = ct.create_string_buffer(cp.W32_ROW_BYTES * n)
        self.overlays = ct.create_string_buffer(cp.OVERLAY_TOTAL_BYTES * n)
        base_r = ct.addressof(self.rows)
        base_o = ct.addressof(self.overlays)
        self.lanes = [
            (base_r + i * cp.W32_ROW_BYTES, base_o + i * cp.OVERLAY_TOTAL_BYTES)
            for i in range(n)
        ]
        for cfg, (_, ov) in zip(configs, self.lanes, strict=True):
            ct.memmove(ov, cfg, len(cfg))

    def state(self, i: int) -> bytes:
        row_ptr, ov_ptr = self.lanes[i]
        return ct.string_at(row_ptr, cp.W32_ROW_BYTES) + ct.string_at(ov_ptr, cp.OVERLAY_PERSIST_BYTES)

    def load(self, i: int, state: bytes) -> None:
        if len(state) != cp.CANONICAL_BYTES:
            raise ValueError("invalid canonical state size")
        row_ptr, ov_ptr = self.lanes[i]
        ct.memmove(row_ptr, state[:cp.W32_ROW_BYTES], cp.W32_ROW_BYTES)
        ct.memmove(ov_ptr, state[cp.W32_ROW_BYTES:], cp.OVERLAY_PERSIST_BYTES)
        ct.memset(ov_ptr + cp.OVERLAY_PERSIST_BYTES, 0, cp.SITES)

    def step_cpu(self, lib: ct.CDLL, steps: int, pool: ThreadPoolExecutor,
                 freeze_mutations: bool = False) -> None:
        def _one(lane: tuple[int, int]) -> None:
            if freeze_mutations:
                rc = lib.serial_ex(lane[0], lane[1], steps, 1)
            else:
                rc = lib.serial(lane[0], lane[1], steps)
            if rc != 0:
                raise RuntimeError(f"sixrow CPU kernel rejected state (rc={rc})")
        if len(self.lanes) == 1:
            _one(self.lanes[0])
        else:
            list(pool.map(_one, self.lanes))


def _decode_native_policy(state: bytes, slot: int) -> list[int]:
    weights = [0] * (cp.ACTIONS * cp.FEATURES)
    for action in range(cp.ACTIONS):
        for group in range(4):
            off = cp.W32_EXPRESSED_POLICY_OFFSET + ((action * 4 + group) * cp.CAPACITY + slot) * 4
            b0, b1, b2, b3 = struct.unpack_from("<4b", state, off)
            base = action * cp.FEATURES + group * 4
            weights[base:base + 4] = [b0, b1, b2, b3]
    return weights


def _decode_strand(state: bytes, offset: int) -> tuple[list[int], int, list[int]]:
    bases = list(struct.unpack_from("<90b", state, offset))
    size = state[offset + 90]
    tags = list(struct.unpack_from("<3I", state, offset + 92))
    return bases[:cp.OFFSETS[size]], size, tags


def _decode_agent(state: bytes, slot: int, stratum: str) -> dict[str, Any]:
    uid = struct.unpack_from("<Q", state, cp.W32_UID_OFFSET + slot * 8)[0]
    parent_a = struct.unpack_from("<Q", state, cp.W32_PARENT_A_OFFSET + slot * 8)[0]
    parent_b = struct.unpack_from("<Q", state, cp.W32_PARENT_B_OFFSET + slot * 8)[0]
    birth_tick = struct.unpack_from("<Q", state, cp.W32_BIRTH_TICK_OFFSET + slot * 8)[0]
    energy = struct.unpack_from("<h", state, cp.W32_ENERGY_OFFSET + slot * 2)[0]
    health = struct.unpack_from("<h", state, cp.W32_HEALTH_OFFSET + slot * 2)[0]
    age = struct.unpack_from("<H", state, cp.W32_AGE_OFFSET + slot * 2)[0]
    site = struct.unpack_from("<H", state, cp.W32_POSITION_OFFSET + slot * 2)[0]

    def _u32(name: str) -> int:
        return struct.unpack_from("<I", state, cp.OVERLAY_LAYOUT[name][0] + slot * 4)[0]

    def _i32(name: str) -> int:
        return struct.unpack_from("<i", state, cp.OVERLAY_LAYOUT[name][0] + slot * 4)[0]

    def _u8(name: str) -> int:
        return state[cp.OVERLAY_LAYOUT[name][0] + slot]

    cfg_off = cp.OVERLAY_LAYOUT["config"][0]
    cfg_map = dict(zip(cp.CONFIG_FIELDS, struct.unpack_from(cp.CONFIG_FMT, state, cfg_off)))
    g_off = cp.OVERLAY_LAYOUT["genes"][0] + slot * cp.GENES_BYTES
    strand_a, size_a, tags_a = _decode_strand(state, g_off)
    strand_b, size_b, tags_b = _decode_strand(state, g_off + cp.STRAND_BYTES)
    s00, s01, s10, s11 = struct.unpack_from("<4B", state, g_off + 2 * cp.STRAND_BYTES)
    rows = max(size_a, size_b)
    width = cp.OFFSETS[rows]
    summed = [
        (strand_a[i] if i < len(strand_a) else 0) + (strand_b[i] if i < len(strand_b) else 0)
        for i in range(width)
    ]
    n_off = cp.OVERLAY_LAYOUT["net"][0] + slot * cp.NET_BYTES
    h_vals = list(struct.unpack_from("<6i", state, n_off))
    private_state = h_vals[:rows]
    d_off = cp.OVERLAY_LAYOUT["diag"][0] + slot * cp.MAX_ROWS
    diag_vals = list(struct.unpack_from("<6b", state, d_off))[:rows]

    obs_off = cp.OVERLAY_LAYOUT["last"][0] + slot * cp.OBS_BYTES
    obs_raw = struct.unpack_from(cp.OBS_FMT, state, obs_off)
    if obs_raw[0] < 0:
        feat_logits = None
    else:
        feat_logits = {
            "tick": obs_raw[0],
            "cue": obs_raw[1],
            "true_feedback": obs_raw[2],
            "obs_feedback": obs_raw[3],
            "action": obs_raw[4],
            "energy_before": obs_raw[5],
            "health_before": obs_raw[6],
            "site": obs_raw[7],
            "features": list(obs_raw[8:24]),
            "logits": list(obs_raw[24:31]),
            "sixrow_offsets": list(obs_raw[31:38]),
        }

    m_bits = _u8("marker_bits")
    f_bits = _u8("fb_bits")
    p_bits = _u8("pol_bits")
    arm_name = cp.ALL_ARMS[cfg_map["arm"]]
    rec = {
        "uid": int(uid),
        "parent_a_uid": int(parent_a),
        "parent_b_uid": int(parent_b),
        "generation_depth": int(_u32("gen_depth")),
        "age": int(age),
        "slot": int(slot),
        "sample_stratum": stratum,
        "physiology": {
            "energy": int(energy),
            "health": int(health),
            "site": int(site),
            "birth_tick": int(birth_tick),
        },
        "native_policy_weights": _decode_native_policy(state, slot),
        "sixrow_weights": {
            "rows": int(rows),
            "max_rows": int(cfg_map["max_rows"]),
            "strand_a": strand_a,
            "strand_b": strand_b,
            "strand_a_size": int(size_a),
            "strand_b_size": int(size_b),
            "silent": [[int(s00), int(s01)], [int(s10), int(s11)]],
            "summed_genes": summed,
            "marks_a": tags_a,
            "marks_b": tags_b,
            "diag": diag_vals,
            "self_connections": bool(cfg_map["self_connections"]),
            "zero_external_tables": True,
            "zero_hidden_layers": True,
        },
        "private_state": private_state,
        "features_and_logits": feat_logits,
        "mutations": {
            "agent_birth_mutations": int(_u32("agent_mutations")),
            "slot_ctrl_mutations": int(_u32("mutations")),
            "slot_point_changes": int(_u32("point_changes")),
            "slot_additions": int(_u32("additions")),
            "slot_deletions": int(_u32("deletions")),
        },
        "exposure": {
            "decisions": int(_u32("decisions")),
            "gathers": int(_u32("gathers")),
            "good_gathers": int(_u32("good_gathers")),
            "bad_gathers": int(_u32("bad_gathers")),
            "empty_gathers": int(_u32("empty_gathers")),
            "rests": int(_u32("rests")),
            "moves": int(_u32("moves")),
            "paid": int(_u32("agent_paid")),
            "intake_sum": int(_i32("intake_sum")),
            "marker_bits": int(m_bits),
            "fb_bits": int(f_bits),
            "pol_bits": int(p_bits),
            "both_markers": (m_bits == 3),
            "both_feedback_signs": (f_bits == 3),
            "multi_polarity": (p_bits == 3),
            "births_as_parent": int(_u32("births_as_parent")),
        },
    }
    if arm_name == "adaptive":
        rec["diagnostic_ref_pol"] = int(_u8("ref_pol"))
    return rec


def export_descendants(
    state: bytes,
    *,
    origin: int,
    arm: str,
    sample_size: int = 8,
    tick: int | None = None,
) -> dict[str, Any]:
    """Deterministically export a bounded stratified sample of living founders & descendants.

    Never restricts sampling to UID 1 and never dumps the entire population when
    ``alive > sample_size``. Pure function of canonical state bytes.
    """
    if len(state) != cp.CANONICAL_BYTES:
        raise ValueError("invalid canonical state size")
    header = struct.unpack_from("<24Q", state, cp.W32_HEADER_OFFSET)
    actual_tick = int(header[1]) if tick is None else int(tick)
    alive_words = struct.unpack_from("<16I", state, cp.W32_ALIVE_OFFSET)
    gen_off = cp.OVERLAY_LAYOUT["gen_depth"][0]
    net_off = cp.OVERLAY_LAYOUT["net"][0]

    living: list[tuple[int, int, int, int]] = []  # (slot, uid, gen_depth, energy)
    width_hist: dict[str, int] = {}
    founders_alive = 0
    descendants_alive = 0
    depth_sum = 0
    max_depth = 0
    for slot in range(cp.CAPACITY):
        if not ((alive_words[slot >> 5] >> (slot & 31)) & 1):
            continue
        uid = struct.unpack_from("<Q", state, cp.W32_UID_OFFSET + slot * 8)[0]
        depth = struct.unpack_from("<I", state, gen_off + slot * 4)[0]
        energy = struct.unpack_from("<h", state, cp.W32_ENERGY_OFFSET + slot * 2)[0]
        width = state[net_off + slot * cp.NET_BYTES + 87]
        key_w = str(int(width))
        width_hist[key_w] = width_hist.get(key_w, 0) + 1
        if depth == 0:
            founders_alive += 1
        else:
            descendants_alive += 1
        depth_sum += depth
        if depth > max_depth:
            max_depth = depth
        living.append((slot, int(uid), int(depth), int(energy)))

    n_alive = len(living)
    chosen: list[tuple[int, str]] = []
    seen_slots: set[int] = set()
    if sample_size > 0 and n_alive > 0:
        if n_alive <= sample_size:
            for slot, _uid, depth, _e in sorted(living, key=lambda x: x[1]):
                chosen.append((slot, "founder" if depth == 0 else "descendant"))
        else:
            # 1. Top energy (prioritizing descendants when available)
            k_top = max(1, sample_size // 4)
            by_energy = sorted(living, key=lambda x: (-int(x[2] > 0), -x[3], x[1]))
            for slot, _uid, _depth, _e in by_energy[:k_top]:
                chosen.append((slot, "top_energy"))
                seen_slots.add(slot)
            # 2. Deepest lineage descendants
            k_deep = max(1, sample_size // 4)
            rem = [x for x in living if x[0] not in seen_slots]
            by_depth = sorted(rem, key=lambda x: (-x[2], x[1]))
            for slot, _uid, depth, _e in by_depth[:k_deep]:
                if len(chosen) >= sample_size:
                    break
                chosen.append((slot, "deepest_lineage" if depth > 0 else "founder"))
                seen_slots.add(slot)
            # 3. Deterministic uniform random fill over remaining living agents
            rem = [x for x in living if x[0] not in seen_slots]
            rem.sort(key=lambda x: sha256(f"{origin}:{arm}:{actual_tick}:{x[1]}".encode()).digest())
            for slot, _uid, depth, _e in rem[: max(0, sample_size - len(chosen))]:
                chosen.append((slot, "founder" if depth == 0 else "random_descendant"))
                seen_slots.add(slot)

    samples = [_decode_agent(state, slot, stratum) for slot, stratum in chosen]
    return {
        "origin": origin,
        "arm": arm,
        "tick": actual_tick,
        "extinct": (n_alive == 0),
        "population_stats": {
            "alive": n_alive,
            "founders_alive": founders_alive,
            "descendants_alive": descendants_alive,
            "max_gen_depth": max_depth,
            "mean_gen_depth": (depth_sum / n_alive) if n_alive else 0.0,
            "row_width_histogram": dict(sorted(width_hist.items())),
        },
        "sample_count": len(samples),
        "samples": samples,
    }


def _summarize_world(state: bytes, req: dict[str, Any], origin: int, arm: str,
                     snapshots: list[dict[str, Any]], checkpoints: dict[str, str]) -> dict[str, Any]:
    h = struct.unpack_from("<24Q", state, cp.W32_HEADER_OFFSET)
    if h[4] != 0 or h[3] + h[16] != 256 + h[15] or h[2] != 257 + h[15] or h[1] != h[5]:
        raise ValueError("population, UID, or physical clock invariant violation")
    if h[3] > 0 and h[1] != req["horizon_ticks"]:
        raise ValueError(f"living world stopped early at {h[1]} != {req['horizon_ticks']}")

    def _sum_u32(name: str) -> int:
        return sum(struct.unpack_from(f"<{cp.CAPACITY}I", state, cp.OVERLAY_LAYOUT[name][0]))

    def _sum_i32(name: str) -> int:
        return sum(struct.unpack_from(f"<{cp.CAPACITY}i", state, cp.OVERLAY_LAYOUT[name][0]))

    m_off = cp.OVERLAY_LAYOUT["marker_bits"][0]
    f_off = cp.OVERLAY_LAYOUT["fb_bits"][0]
    p_off = cp.OVERLAY_LAYOUT["pol_bits"][0]
    g_off = cp.OVERLAY_LAYOUT["gen_depth"][0]
    d_off = cp.OVERLAY_LAYOUT["diag"][0]
    n_off = cp.OVERLAY_LAYOUT["net"][0]
    alive_words = struct.unpack_from("<16I", state, cp.W32_ALIVE_OFFSET)
    both_markers = 0
    both_fb = 0
    multi_pol = 0
    max_depth = 0
    living_desc = 0
    diag_nonzero_agents = 0
    diag_pos_edges = 0
    diag_neg_edges = 0
    for slot in range(cp.CAPACITY):
        if state[m_off + slot] == 3:
            both_markers += 1
        if state[f_off + slot] == 3:
            both_fb += 1
        if state[p_off + slot] == 3:
            multi_pol += 1
        if (alive_words[slot >> 5] >> (slot & 31)) & 1:
            d = struct.unpack_from("<I", state, g_off + slot * 4)[0]
            if d > max_depth:
                max_depth = d
            if d > 0:
                living_desc += 1
            width = state[n_off + slot * cp.NET_BYTES + 87]
            d_vals = struct.unpack_from("<6b", state, d_off + slot * cp.MAX_ROWS)
            agent_has_diag = False
            for i in range(width):
                if d_vals[i] > 0:
                    diag_pos_edges += 1
                    agent_has_diag = True
                elif d_vals[i] < 0:
                    diag_neg_edges += 1
                    agent_has_diag = True
            if agent_has_diag:
                diag_nonzero_agents += 1

    ctrl_muts = _sum_u32("mutations")
    meta = cp.arm_metadata(arm)
    return {
        "origin": origin,
        "arm": arm,
        "diagnostic_only": meta["diagnostic_only"],
        "inside_evolving_population": meta["inside_evolving_population"],
        "self_connections": req["self_connections"],
        "input_mode": req["input_mode"],
        "growth_mode": req["growth_mode"],
        "horizon_ticks": req["horizon_ticks"],
        "physical_ticks": int(h[1]),
        "extinct": (int(h[3]) == 0),
        "alive": int(h[3]),
        "births": int(h[15]),
        "deaths": int(h[16]),
        "living_descendants": living_desc,
        "max_gen_depth": max_depth,
        "native_mutations": int(h[17]),
        "controller_mutations": ctrl_muts,
        "mutations_total": int(h[17]) + ctrl_muts,
        "point_changes": _sum_u32("point_changes"),
        "additions": _sum_u32("additions"),
        "deletions": _sum_u32("deletions"),
        "growth_eligible": _sum_u32("growth_eligible"),
        "diag_copies": _sum_u32("diag_copies"),
        "diag_nonzero_agents": diag_nonzero_agents,
        "diag_pos_edges": diag_pos_edges,
        "diag_neg_edges": diag_neg_edges,
        "lag7_probes": _sum_u32("lag7_probes"),
        "lag7_hidden_delta": _sum_u32("lag7_hidden_delta"),
        "lag7_score_delta": _sum_u32("lag7_score_delta"),
        "lag7_action_delta": _sum_u32("lag7_action_delta"),
        "decisions": _sum_u32("decisions"),
        "gathers": _sum_u32("gathers"),
        "good_gathers": _sum_u32("good_gathers"),
        "bad_gathers": _sum_u32("bad_gathers"),
        "empty_gathers": _sum_u32("empty_gathers"),
        "rests": _sum_u32("rests"),
        "moves": _sum_u32("moves"),
        "paid": _sum_u32("paid"),
        "intake_sum": _sum_i32("intake_sum"),
        "slots_both_markers": both_markers,
        "slots_both_fb_signs": both_fb,
        "slots_multi_polarity": multi_pol,
        "digest": sha256(state).hexdigest(),
        "checkpoints": checkpoints,
        "snapshots": snapshots,
    }


def _advance_batch(
    lib: ct.CDLL,
    handle: ct.c_void_p,
    batch: _BatchBuffers,
    steps: int,
    req: dict[str, Any],
    upload: bool,
    pool: ThreadPoolExecutor,
    timing: dict[str, float],
    freeze_mutations: bool = False,
) -> bool:
    if steps <= 0:
        return upload
    if req["backend"] == "cuda":
        ms = (ct.c_float * 3)()
        if freeze_mutations:
            err = lib.advance_ex(
                handle, len(batch.lanes), batch.rows, batch.overlays,
                steps, req["dispatch_ticks"], upload, True, ms,
            )
        else:
            err = lib.advance(
                handle, len(batch.lanes), batch.rows, batch.overlays,
                steps, req["dispatch_ticks"], upload, ms,
            )
        if err:
            raise RuntimeError("sixrow CUDA advance: " + err.decode())
        timing["upload"] += ms[0] / 1000.0
        timing["execution"] += ms[1] / 1000.0
        timing["download"] += ms[2] / 1000.0
        return False
    t0 = CLOCK()
    batch.step_cpu(lib, steps, pool, freeze_mutations=freeze_mutations)
    timing["execution"] += CLOCK() - t0
    return upload


def _run_assignments(
    lib: ct.CDLL,
    req: dict[str, Any],
    assignments: list[tuple[int, str]],
    source: str,
    *,
    initial_checkpoints: dict[tuple[int, str], bytes] | None = None,
    checkpoint_dir: Path | None = None,
    stop_at_tick: int | None = None,
    freeze_mutations: bool = False,
    timing: dict[str, float],
) -> tuple[list[dict[str, Any]], dict[tuple[int, str], bytes]]:
    cuda = req["backend"] == "cuda"
    horizon = req["horizon_ticks"]
    target_tick = horizon if stop_at_tick is None else int(stop_at_tick)
    if not (0 <= target_tick <= horizon):
        raise ValueError(f"stop_at_tick={target_tick} outside [0, {horizon}]")
    size = req["batch_width"]
    chunk = req["chunk_ticks"]
    sample_set = set(req["sample_horizons"])
    out_worlds: list[dict[str, Any]] = []
    final_ckpts: dict[tuple[int, str], bytes] = {}
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    with _device_ctx(lib, min(size, len(assignments)), cuda) as handle, \
            ThreadPoolExecutor(max_workers=req["workers"]) as pool:
        for base in range(0, len(assignments), size):
            sub = assignments[base:base + size]
            configs = [cp.pack_config(req, o, a) for o, a in sub]
            asg_digests = [cp.assignment_sha256(req, o, a) for o, a in sub]
            batch = _BatchBuffers(configs)
            t0 = CLOCK()
            start_cursors: list[int] = []
            living_cursors: list[int] = []
            for i, (origin, arm) in enumerate(sub):
                if initial_checkpoints is not None:
                    blob = initial_checkpoints[(origin, arm)]
                    state, cur = cp.restore_checkpoint(
                        blob,
                        source_digest=source,
                        assignment_digest=asg_digests[i],
                        horizon_ticks=horizon,
                        config_bytes=configs[i],
                    )
                    batch.load(i, state)
                    start_cursors.append(cur)
                    active = struct.unpack_from("<Q", state, cp.W32_HEADER_OFFSET + 24)[0]
                    if active > 0:
                        living_cursors.append(cur)
                else:
                    rc = lib.founders(*batch.lanes[i])
                    if rc != 0:
                        raise RuntimeError(f"sixrow founders rejected config (rc={rc})")
                    start_cursors.append(0)
                    living_cursors.append(0)
            if living_cursors:
                if len(set(living_cursors)) != 1:
                    raise ValueError(f"mixed living resume cursors inside one batch: {set(living_cursors)}")
                cursor = living_cursors[0]
            else:
                # Every lane in this batch is already extinct; kernels are no-ops.
                cursor = target_tick
            if cursor > target_tick:
                raise ValueError(f"resume cursor {cursor} > target_tick {target_tick}")
            timing["setup"] += CLOCK() - t0

            snapshots_by_i: list[list[dict[str, Any]]] = [[] for _ in sub]
            ckpts_by_i: list[dict[str, str]] = [{} for _ in sub]
            if cursor in sample_set and cursor < target_tick:
                t_s = CLOCK()
                for i, (origin, arm) in enumerate(sub):
                    snapshots_by_i[i].append(
                        export_descendants(
                            batch.state(i), origin=origin, arm=arm,
                            sample_size=req["sample_size"], tick=cursor,
                        )
                    )
                timing["sampling"] += CLOCK() - t_s

            # Build strictly increasing event schedule: chunk boundaries, sample horizons, target_tick.
            events: set[int] = {target_tick}
            if cursor < target_tick:
                nxt = cursor + chunk
                while nxt < target_tick:
                    events.add(nxt)
                    nxt += chunk
                for sh in sample_set:
                    if cursor < sh <= target_tick:
                        events.add(sh)
            upload = True
            for tick in sorted(events):
                steps = tick - cursor
                upload = _advance_batch(
                    lib, handle, batch, steps, req, upload, pool, timing,
                    freeze_mutations=freeze_mutations,
                )
                cursor = tick
                t_v = CLOCK()
                for i, (origin, arm) in enumerate(sub):
                    state = batch.state(i)
                    if tick in sample_set:
                        snapshots_by_i[i].append(
                            export_descendants(
                                state, origin=origin, arm=arm,
                                sample_size=req["sample_size"], tick=tick,
                            )
                        )
                    if tick == target_tick or tick % chunk == 0:
                        h = struct.unpack_from("<24Q", state, cp.W32_HEADER_OFFSET)
                        blob = cp.seal_checkpoint(
                            state,
                            source_digest=source,
                            assignment_digest=asg_digests[i],
                            horizon_ticks=horizon,
                            next_tick=int(h[1]),
                            config_bytes=configs[i],
                        )
                        ckpts_by_i[i][str(tick)] = sha256(blob).hexdigest()
                        if checkpoint_dir is not None and tick == target_tick:
                            out_path = checkpoint_dir / f"o{origin}_{arm}_t{tick}.ckpt"
                            out_path.write_bytes(blob)
                        if tick == target_tick:
                            final_ckpts[(origin, arm)] = blob
                timing["verification"] += CLOCK() - t_v

            t_sum = CLOCK()
            for i, (origin, arm) in enumerate(sub):
                state = batch.state(i)
                if target_tick == horizon:
                    out_worlds.append(_summarize_world(state, req, origin, arm, snapshots_by_i[i], ckpts_by_i[i]))
                else:
                    h = struct.unpack_from("<24Q", state, cp.W32_HEADER_OFFSET)
                    out_worlds.append({
                        "origin": origin,
                        "arm": arm,
                        "horizon_ticks": horizon,
                        "physical_ticks": int(h[1]),
                        "alive": int(h[3]),
                        "extinct": (int(h[3]) == 0),
                        "digest": sha256(state).hexdigest(),
                        "checkpoints": ckpts_by_i[i],
                        "snapshots": snapshots_by_i[i],
                    })
            timing["verification"] += CLOCK() - t_sum
    return out_worlds, final_ckpts


def _build_result_envelope(
    *,
    req: dict[str, Any],
    source: str,
    sem_sha: str,
    exec_sha: str,
    build_sha: str,
    temp_build_dir: str,
    stopped_tick: int,
    logical_ticks: int,
    phys_ticks: int,
    timing: dict[str, float],
    worlds: list[dict[str, Any]],
    include_throughput: bool,
    freeze_mutations: bool = False,
    ckpts: dict[tuple[int, str], bytes] | None = None,
) -> dict[str, Any]:
    in_meta = cp.input_mode_metadata(req["input_mode"])
    scientific_payload = {
        "schema_version": cp.SCHEMA_REQUEST,
        "experimental_status": "unqualified",
        "erg_commissioned": False,
        "source_sha256": source,
        "semantic_sha256": sem_sha,
        "self_connections": req["self_connections"],
        "input_mode": req["input_mode"],
        "growth_mode": req["growth_mode"],
        "externally_supplied_computation": in_meta["externally_supplied_computation"],
        "native_sensors_unchanged": in_meta["native_sensors_unchanged"],
        "horizon_ticks": req["horizon_ticks"],
        "stopped_at_tick": stopped_tick,
        "logical_world_ticks": logical_ticks,
        "physical_world_ticks": phys_ticks,
        "worlds": worlds,
    }
    if freeze_mutations:
        scientific_payload["freeze_mutations"] = True
    sci_sha = cp.canonical_digest(scientific_payload)
    exec_meta: dict[str, Any] = {
        "backend": req["backend"],
        "workers": req["workers"],
        "batch_width": req["batch_width"],
        "dispatch_ticks": req["dispatch_ticks"],
        "chunk_ticks": req["chunk_ticks"],
        "resume_cursor": req["resume_cursor"],
        "execution_sha256": exec_sha,
        "build_sha256": build_sha,
        "temp_build_dir": temp_build_dir,
        "seconds": dict(timing),
    }
    if freeze_mutations:
        exec_meta["freeze_mutations"] = True
    exec_tps = (phys_ticks / timing["execution"]) if timing["execution"] > 0 else 0.0
    wall_tps = (phys_ticks / timing["wall"]) if timing["wall"] > 0 else 0.0
    if include_throughput:
        exec_meta["world_ticks_per_second"] = exec_tps
        exec_meta["wall_world_ticks_per_second"] = wall_tps
    exec_meta_sha = cp.canonical_digest(exec_meta)
    result: dict[str, Any] = {
        "schema_version": cp.SCHEMA_REQUEST,
        "experimental_status": "unqualified",
        "erg_commissioned": False,
        "backend": req["backend"],
        "self_connections": req["self_connections"],
        "input_mode": req["input_mode"],
        "growth_mode": req["growth_mode"],
        "externally_supplied_computation": in_meta["externally_supplied_computation"],
        "native_sensors_unchanged": in_meta["native_sensors_unchanged"],
        "source_sha256": source,
        "semantic_sha256": sem_sha,
        "execution_sha256": exec_sha,
        "scientific_sha256": sci_sha,
        "execution_metadata": exec_meta,
        "execution_metadata_sha256": exec_meta_sha,
        "build_sha256": build_sha,
        "horizon_ticks": req["horizon_ticks"],
        "stopped_at_tick": stopped_tick,
        "logical_world_ticks": logical_ticks,
        "physical_world_ticks": phys_ticks,
        "seconds": timing,
        "worlds": worlds,
    }
    if include_throughput:
        result["world_ticks_per_second"] = exec_tps
        result["wall_world_ticks_per_second"] = wall_tps
    if freeze_mutations:
        result["freeze_mutations"] = True
    if ckpts is not None:
        result["checkpoint_blobs"] = ckpts
    return result


def run_sixrow_campaign(
    request: dict[str, Any],
    *,
    checkpoint_dir: Path | None = None,
    stop_at_tick: int | None = None,
    return_checkpoints: bool = False,
) -> dict[str, Any]:
    """Run a validated ``eiel.sixrow_evolution.request.v1`` campaign on CPU or CUDA."""
    t_start = CLOCK()
    req = cp.validate_request(request)
    if sys.byteorder != "little":
        raise RuntimeError("sixrow canonical ABI requires little-endian host")
    source = cp.source_sha256()
    sem_sha = cp.semantic_sha256(req)
    exec_sha = cp.execution_sha256(req)
    assignments = list(itertools.product(req["origins"], req["arms"]))
    cuda = req["backend"] == "cuda"
    timing = dict(compilation=0.0, setup=0.0, upload=0.0, execution=0.0,
                  download=0.0, sampling=0.0, verification=0.0)
    with _compiled_session(cuda, timeout=float(req["wall_seconds"])) as (lib, build_sha, temp_build_dir):
        timing["compilation"] = CLOCK() - t_start
        worlds, ckpts = _run_assignments(
            lib, req, assignments, source,
            checkpoint_dir=checkpoint_dir,
            stop_at_tick=stop_at_tick,
            timing=timing,
        )
    if cp.source_sha256() != source:
        raise ValueError("sixrow source drift during execution")
    timing["wall"] = CLOCK() - t_start
    stopped_tick = req["horizon_ticks"] if stop_at_tick is None else stop_at_tick
    logical_ticks = stopped_tick * len(worlds)
    phys_ticks = sum(w["physical_ticks"] for w in worlds)
    return _build_result_envelope(
        req=req,
        source=source,
        sem_sha=sem_sha,
        exec_sha=exec_sha,
        build_sha=build_sha,
        temp_build_dir=temp_build_dir,
        stopped_tick=stopped_tick,
        logical_ticks=logical_ticks,
        phys_ticks=phys_ticks,
        timing=timing,
        worlds=worlds,
        include_throughput=True,
        ckpts=ckpts if return_checkpoints else None,
    )


def resume_from_checkpoint(
    request: dict[str, Any],
    checkpoints: dict[tuple[int, str], bytes],
    *,
    checkpoint_dir: Path | None = None,
    stop_at_tick: int | None = None,
    return_checkpoints: bool = False,
    freeze_mutations: bool = False,
) -> dict[str, Any]:
    """Resume exact ``DUET_SIXROW_CKPT_V1`` saves across processes or CPU<->CUDA."""
    if type(freeze_mutations) is not bool:
        raise ValueError(f"freeze_mutations must be bool, got {freeze_mutations!r}")
    t_start = CLOCK()
    req = cp.validate_request(request)
    source = cp.source_sha256()
    sem_sha = cp.semantic_sha256(req)
    exec_sha = cp.execution_sha256(req)
    assignments = list(itertools.product(req["origins"], req["arms"]))
    missing = [a for a in assignments if a not in checkpoints]
    if missing:
        raise ValueError(f"missing checkpoints for assignments: {missing[:4]}")
    cuda = req["backend"] == "cuda"
    timing = dict(compilation=0.0, setup=0.0, upload=0.0, execution=0.0,
                  download=0.0, sampling=0.0, verification=0.0)
    with _compiled_session(cuda, timeout=float(req["wall_seconds"])) as (lib, build_sha, temp_build_dir):
        timing["compilation"] = CLOCK() - t_start
        worlds, ckpts = _run_assignments(
            lib, req, assignments, source,
            initial_checkpoints=checkpoints,
            checkpoint_dir=checkpoint_dir,
            stop_at_tick=stop_at_tick,
            freeze_mutations=freeze_mutations,
            timing=timing,
        )
    if cp.source_sha256() != source:
        raise ValueError("sixrow source drift during resume")
    timing["wall"] = CLOCK() - t_start
    stopped_tick = req["horizon_ticks"] if stop_at_tick is None else stop_at_tick
    logical_ticks = stopped_tick * len(worlds)
    phys_ticks = sum(w["physical_ticks"] for w in worlds)
    return _build_result_envelope(
        req=req,
        source=source,
        sem_sha=sem_sha,
        exec_sha=exec_sha,
        build_sha=build_sha,
        temp_build_dir=temp_build_dir,
        stopped_tick=stopped_tick,
        logical_ticks=logical_ticks,
        phys_ticks=phys_ticks,
        timing=timing,
        worlds=worlds,
        include_throughput=False,
        freeze_mutations=freeze_mutations,
        ckpts=ckpts if return_checkpoints else None,
    )


def evaluate_native_positive_control(
    control: dict[str, Any],
    *,
    self_connections: bool,
    input_mode: str = "native_energy",
    readings: list[int],
    prefix_h: list[int] | None = None,
    replace_lag: int = 0,
    replacement: int = 0,
    native_scores: list[int] | None = None,
    origin: int = 1,
    max_rows: int = cp.MAX_ROWS,
    wall_seconds: int = 120,
) -> dict[str, Any]:
    """Validate representability and execute a positive control in native C++."""
    rep = cp.validate_positive_control(
        control,
        self_connections=self_connections,
        input_mode=input_mode,
        max_rows=max_rows,
    )
    sa_list = control["strand_a"]
    sb_list = control["strand_b"]
    sa_arr = (ct.c_int8 * max(1, len(sa_list)))(*sa_list) if sa_list else (ct.c_int8 * 1)()
    sb_arr = (ct.c_int8 * max(1, len(sb_list)))(*sb_list) if sb_list else (ct.c_int8 * 1)()
    rows = rep["rows"]
    pref = list(control.get("prefix_h", [0] * rows) if prefix_h is None else prefix_h)
    pref_padded = (pref + [0] * cp.MAX_ROWS)[:cp.MAX_ROWS]
    pref_arr = (ct.c_int * cp.MAX_ROWS)(*pref_padded)
    read_arr = (ct.c_int * max(1, len(readings)))(*readings) if readings else (ct.c_int * 1)()
    ns_arr = None
    if native_scores is not None:
        if len(native_scores) != cp.ACTIONS:
            raise ValueError(f"native_scores must have length {cp.ACTIONS}")
        ns_arr = (ct.c_int * cp.ACTIONS)(*native_scores)
    diag_out = (ct.c_int * cp.MAX_ROWS)()
    fact_h = (ct.c_int * cp.MAX_ROWS)()
    alt_h = (ct.c_int * cp.MAX_ROWS)()
    fact_adj = (ct.c_int * cp.ACTIONS)()
    alt_adj = (ct.c_int * cp.ACTIONS)()
    fact_sc = (ct.c_int * cp.ACTIONS)()
    alt_sc = (ct.c_int * cp.ACTIONS)()
    acts = (ct.c_int * 2)()
    feats = (ct.c_int8 * cp.FEATURES)()
    with _compiled_session(False, timeout=float(wall_seconds)) as (lib, _sha, _tmp):
        rc = lib.eval_native_control(
            sa_arr, control["strand_a_size"],
            sb_arr, control["strand_b_size"],
            1 if self_connections else 0,
            pref_arr,
            read_arr, len(readings),
            replace_lag, replacement,
            ns_arr,
            origin,
            diag_out, fact_h, alt_h, fact_adj, alt_adj, fact_sc, alt_sc, acts, feats,
        )
        if rc != 0:
            raise RuntimeError(f"eval_native_control failed (rc={rc})")
    fh = list(fact_h)[:rows]
    ah = list(alt_h)[:rows]
    return {
        "representability": rep,
        "diag": list(diag_out)[:rows],
        "factual_h": fh,
        "altered_h": ah,
        "hidden_delta": (fh != ah),
        "factual_adjustments": list(fact_adj),
        "altered_adjustments": list(alt_adj),
        "factual_scores": list(fact_sc),
        "altered_scores": list(alt_sc),
        "factual_action": int(acts[0]),
        "altered_action": int(acts[1]),
        "native_features": list(feats),
        "used_native_controller_action": (native_scores is None),
    }


def preview_schedule(request: dict[str, Any], ticks: int | None = None) -> dict[str, Any]:
    """Generate the exact native V2 schedule steps for leakage auditing."""
    req = cp.validate_request(request)
    n_ticks = req["horizon_ticks"] if ticks is None else int(ticks)
    if n_ticks < 0:
        raise ValueError("ticks must be >= 0")
    cfg = cp.pack_config(req, req["origins"][0], req["arms"][0])
    pol = (ct.c_int32 * max(1, n_ticks))()
    blank = (ct.c_uint8 * max(1, n_ticks))()
    switched = (ct.c_uint8 * max(1, n_ticks))()
    cue = (ct.c_int32 * max(1, n_ticks))()
    with _compiled_session(False, timeout=float(req["wall_seconds"])) as (lib, _sha, _tmp):
        rc = lib.preview_schedule(cfg, n_ticks, pol, blank, switched, cue)
        if rc != 0:
            raise RuntimeError(f"preview_schedule rejected config (rc={rc})")
    steps = [
        {
            "tick": t,
            "polarity": int(pol[t]),
            "blank": bool(blank[t]),
            "switched": bool(switched[t]),
            "cue_sign": int(cue[t]),
        }
        for t in range(n_ticks)
    ]
    return {
        "schema": "eiel.sixrow_evolution.schedule_preview.v1",
        "mode": req["schedule"]["mode"],
        "schedule_seed": req["schedule_seed"],
        "field_seed": req["field_seed"],
        "ticks": n_ticks,
        "steps": steps,
    }
