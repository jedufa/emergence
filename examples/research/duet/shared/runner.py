"""Bounded native Duet D2 adapter. Invoked only inside an admitted panel."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes as ct
from hashlib import sha256
import itertools
from pathlib import Path
import struct
import subprocess
import sys
import time

from . import checkpoint as cp
from .specialize import generate
from .science import ARMS, HERE, semantic_sha256, source_sha256, validate

CLOCK = time.perf_counter
CXX = "g++-13"
FLAGS = ["-O3", "-fPIC", "-fno-strict-aliasing"]


def build(work, cuda, remaining):
    """Build only fixed source inputs. No operator arguments become compiler flags."""
    generate(work)
    target = work / "d2.so"

    def compile_stage(args):
        with (work / "compile.log").open("ab") as log:
            subprocess.run(args, cwd=work, check=True, timeout=remaining(),
                           stdout=log, stderr=subprocess.STDOUT)
    # Only make_row is linked from the historical reference.
    compile_stage([CXX, "-std=c++20", *FLAGS, "-c", HERE.parent/"experience/cuda/reference.cpp"])
    includes = ["-I", work, "-I", HERE]
    compile_stage([CXX, "-std=c++20", *FLAGS, *includes, "-c", HERE/"host.cpp"])
    if cuda:
        compile_stage(["nvcc", "-ccbin", CXX, "-std=c++17", "-O3", "-arch=sm_75",
                       "--extended-lambda", "--expt-relaxed-constexpr",
                       "-Xcompiler=-fPIC,-fno-strict-aliasing", "-shared", *includes, HERE/"device.cu",
                       "reference.o", "host.o", "-o", target])
    else:
        compile_stage([CXX, "-shared", "reference.o", "host.o", "-o", target])
    return target


def library(path, cuda):
    lib = ct.CDLL(str(path))
    ptr, num = ct.c_void_p, ct.c_int
    lib.founders.argtypes = [ptr, ptr]
    lib.founders.restype = None
    lib.serial.argtypes = [ptr, ptr, num]
    lib.serial.restype = num
    if cuda:
        lib.allocate.argtypes = [ct.POINTER(ptr), num]
        lib.allocate.restype = ct.c_char_p
        lib.advance.argtypes = [ptr, num, ptr, ptr, num, num, ct.c_bool, ct.POINTER(ct.c_float)]
        lib.advance.restype = ct.c_char_p
        lib.release.argtypes = [ptr]
        lib.release.restype = None
    return lib


def check(error):
    if error:
        raise RuntimeError("D2 CUDA: " + error.decode())


@contextmanager
def device(lib, n, cuda):
    handle = ct.c_void_p()
    try:
        if cuda:
            check(lib.allocate(ct.byref(handle), n))
        yield handle
    finally:
        if handle:
            lib.release(handle)


def configuration(req, origin, arm):
    gaps = req["gap_ticks"]
    return struct.pack("<23I", origin, req["field"], req["states"], ARMS.index(arm),
                       req["cost"], int(req["d4"]), len(gaps), *gaps, *([0]*(16-len(gaps))))


class Batch:
    def __init__(self, configs):
        self.rows = ct.create_string_buffer(cp.ROW*len(configs))
        self.overlays = ct.create_string_buffer(cp.OVERLAY*len(configs))
        self.lanes = [(ct.addressof(self.rows) + i*cp.ROW,
                       ct.addressof(self.overlays) + i*cp.OVERLAY)
                      for i in range(len(configs))]
        for config, (_, overlay) in zip(configs, self.lanes):
            ct.memmove(overlay, config, len(config))

    def state(self, i):
        row, overlay = self.lanes[i]
        return ct.string_at(row, cp.ROW) + ct.string_at(overlay, cp.SIZE-cp.ROW)

    def replace(self, i, state):
        row, overlay = self.lanes[i]
        ct.memmove(row, state, cp.ROW)
        ct.memmove(overlay, state[cp.ROW:], cp.SIZE-cp.ROW)
        ct.memset(overlay + cp.SIZE-cp.ROW, 0, 1024)

    def serial(self, lib, steps, pool):
        def step(lane):
            if lib.serial(*lane, steps):
                raise RuntimeError("D2 CPU kernel rejected state")
        list(pool.map(step, self.lanes))


def focal(state, arm, tick, history, genome):
    if history and not history[-1]["alive"]:
        return
    event = struct.unpack_from("<8i", state, cp.LAYOUT["decision"][0])
    clock, cue, feedback, before, after, action, alternate, energy = event
    if clock != tick-1:
        raise ValueError("missing UID 1 decision")
    alive = bool(state[31936] & 1 and struct.unpack_from("<Q", state, 32000)[0] == 1)
    history.append(dict(tick=clock, uid=1, cue=cue, feedback=feedback, genome=genome,
                        observed_feedback=0 if arm == "uninformative" else feedback,
                        state_before=before, state_after=after, action=action,
                        masked_action=alternate, energy_before=energy, alive=alive,
                        energy_after=struct.unpack_from("<h", state, 24768)[0] if alive else None))


def summary(state, req, world):
    h = struct.unpack_from("<24Q", state)
    if (h[4] or h[3]+h[16] != 256+h[15] or h[2] != 257+h[15] or
            h[1] != h[5] or (h[3] and h[1] != req["total_ticks"])):
        raise ValueError("D2 population, descent or physical clock mismatch")
    paid = sum(struct.unpack_from("<512I", state, cp.LAYOUT["paid"][0]))
    edits = sum(struct.unpack_from("<512I", state, cp.LAYOUT["mutations"][0]))
    world.update(ticks=req["total_ticks"], physical_ticks=h[1], alive=h[3], deaths=h[16],
                 births=h[15], mutations=h[17]+edits, controller_mutations=edits,
                 paid=paid, digest=sha256(state).hexdigest())


def panel(lib, handle, req, assignments, source, model, pool, timing, remaining):
    cuda, trace = req["backend"] == "cuda", req["trace"]
    n = len(assignments)
    configs = [configuration(req, *a) for a in assignments]
    start = CLOCK()
    batch = Batch(configs)
    reference = Batch(configs) if trace else None
    genomes, worlds = [], []
    for i, (origin, arm) in enumerate(assignments):
        lib.founders(*batch.lanes[i])
        state = batch.state(i)
        if trace:
            reference.replace(i, state)
        genomes.append(list(state[cp.ROW+92:cp.ROW+92+96]))
        worlds.append(dict(origin=origin, arm=arm, history=[], checkpoints={}, trajectory=[]))
    total = req["total_ticks"]
    points = set(req["checkpoint_ticks"])
    schedule = range(1, total+1) if trace else [*sorted(points), total]
    timing["setup"] += CLOCK()-start
    cursor, upload = 0, True
    for tick in schedule:
        remaining()
        steps = tick-cursor
        if cuda:
            ms = (ct.c_float*3)()
            check(lib.advance(handle, n, batch.rows, batch.overlays, steps,
                              req["dispatch_ticks"], upload, ms))
            for key, value in zip(("upload", "execution", "download"), ms):
                timing[key] += value/1000
            upload = False
        else:
            start = CLOCK()
            batch.serial(lib, steps, pool)
            timing["execution"] += CLOCK()-start
        start = CLOCK()
        if trace:
            reference.serial(lib, steps, pool)
        for i, world in enumerate(worlds):
            state = batch.state(i)
            if trace:
                expected = reference.state(i)
                cp.compare(expected, state, tick, assignments[i], "post-tick")
                world["trajectory"].append(sha256(state).hexdigest())
                focal(state, world["arm"], tick, world["history"], genomes[i])
            if tick in points:
                blob = cp.seal(state, source, model, tick)
                world["checkpoints"][str(tick)] = sha256(blob).hexdigest()
                restored = cp.restore(blob, source, model, tick, configs[i])
                if trace:
                    # Both consumers import their peer's actual bytes. The
                    # next tick must still agree, including at a blank.
                    other = cp.seal(expected, source, model, tick)
                    reference.replace(i, restored)
                    restored = cp.restore(other, source, model, tick, configs[i])
                batch.replace(i, restored)
                upload = True
            if tick == total:
                summary(state, req, world)
        timing["verification"] += CLOCK()-start
        cursor = tick
    return worlds


def run(request: dict, work: Path, timeout: float) -> dict:
    start = CLOCK()
    def remaining():
        seconds = timeout-(CLOCK()-start)
        if seconds <= 0:
            raise TimeoutError("D2 wall budget expired")
        return seconds
    req = validate(request)
    source, model = source_sha256(), semantic_sha256(req)
    if sys.byteorder != "little" or cp.ROW != 265472 or cp.OVERLAY != 72796:
        raise RuntimeError("unsupported D2 ABI")
    work.mkdir(parents=True, exist_ok=True)
    cuda = req["backend"] == "cuda"
    binary = build(work.resolve(), cuda, remaining)
    lib = library(binary, cuda)
    timing = dict(compilation=CLOCK()-start, setup=0., upload=0., execution=0.,
                  download=0., verification=0.)
    assignments = list(itertools.product(req["origins"], req["arms"]))
    size = req["batch_size"]
    worlds = []
    # Allocate once for the widest physical batch. Reinitialize every lane
    # on its first dispatch, including a partial final batch.
    setup = CLOCK()
    with device(lib, min(size, len(assignments)), cuda) as handle, \
            ThreadPoolExecutor(max_workers=req["workers"]) as pool:
        timing["setup"] += CLOCK()-setup
        for i in range(0, len(assignments), size):
            worlds.extend(panel(lib, handle, req, assignments[i:i+size], source, model, pool,
                                timing, remaining))
    if source_sha256() != source:
        raise ValueError("D2 source drift")
    remaining()
    timing["wall"] = CLOCK()-start
    return dict(worlds=worlds, seconds=timing, build_sha256=sha256(binary.read_bytes()).hexdigest(),
                source_sha256=source, semantic_sha256=model,
                device_buffer_bytes=min(size, len(worlds))*(cp.ROW+cp.OVERLAY+4) if cuda else 0,
                diagnostic="cuda_cpu_exchange" if cuda and req["trace"] else
                           "cpu_restart" if req["trace"] else "native",
                logical_world_ticks=req["total_ticks"]*len(worlds),
                physical_world_ticks=sum(w["physical_ticks"] for w in worlds))
