"""Specialize the pinned W32 kernel in disposable build scratch, as in D4.

The production vector4 verifier requires the original source bytes. No
request content is substituted. Both compilations include this same file.
"""
from hashlib import sha256
from pathlib import Path

NATIVE = Path(__file__).resolve().parents[4] / "engine/perf/cuda_full_evolution_v2/native"
PIN = "cfada1c0c3b97a66be37ed16de445bc6f12626b4aed8c5979df7031628ce46a3"


def generate(work):
    raw = (NATIVE / "full_evolution_v2.cu").read_bytes()
    if sha256(raw).hexdigest() != PIN:
        raise ValueError("unreviewed W32 kernel revision")
    source = raw.decode()

    def splice(start, stop, replacement):
        nonlocal source
        if source.count(start) != 1:
            raise ValueError(f"W32 anchor changed: {start}")
        left = source.index(start)
        right = source.index(stop, left+len(start)) if stop else left+len(start)
        source = source[:left] + replacement + source[right:]

    splice('../../../../examples/research/duet/experience/cuda/overlay.hpp', None,
           'controller.hpp')
    splice('action = controller_action(row, slot, capability_mask, tick_rng_key\n',
           '#ifdef EIEL_W32_WEEK\n                week_action',
           'action = duet::decide(*study, row, slot, tick_rng_key, capability_mask, tick);\n')
    splice('int scores[kActions];\n                duet::scores', '#elif defined(EIEL_W32_WEEK)',
           'action = duet::decide(*study, row, slot, site_tick_rng_key, capability_mask, tick);\n')
    # D2 charges the individual after choosing. Preserve the barrier between
    # the decision and movement passes, and remove only the old pooled bill.
    splice('#ifdef EIEL_W32_DUET\n        if (developing) {\n            for (int d = kWarpSize',
           '        for (int site = static_cast<int>(threadIdx.x); site < kSites; site += kThreads) {',
           '        __syncthreads();\n')
    splice('    __shared__ int bills[kWarpsPerBlock];', None, '')
    splice('        int owed = 0;', None, '')
    splice('#ifdef EIEL_W32_DUET\n        for (int slot = threadIdx.x; slot < kCapacity; slot += kThreads)\n            duet::remember',
           '        finalize_tick_parallel(row, warp_summary_counts);', '')
    (work / "full_evolution_v2.cu").write_text(source)
    (work / "serial_host_v1.hpp").write_bytes((NATIVE / "serial_host_v1.hpp").read_bytes())
