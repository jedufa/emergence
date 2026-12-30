from __future__ import annotations

import math
import numpy as np
import torch


def section(name: str) -> None:
    print(f"\n=== {name} ===")


def test_nan_action_selection_and_clamp() -> None:
    section("A07-016: NaN propagation through temperature/gain clamp and argmax across backends")
    # PyTorch clamp (used in batched_policy.py, batched_gru.py, action_cache.py, runner_policy.py)
    t_nan = torch.tensor([float("nan")], dtype=torch.float32)
    print(f"torch.clamp(NaN, min=0.05) = {torch.clamp(t_nan, min=0.05).item()}")
    print(f"torch.clamp(NaN, min=0.0)  = {torch.clamp(t_nan, min=0.0).item()}")
    print(f"np.maximum(NaN, 0.05)      = {np.maximum(np.float32(np.nan), np.float32(0.05))}")

    # Action selection when logit[3] is NaN and logit[0..6] otherwise max at 2
    row_mid_nan = [0.1, 0.2, 5.0, float("nan"), 0.0, 0.0, 0.0]
    row_first_nan = [float("nan"), 0.2, 5.0, 0.0, 0.0, 0.0, 0.0]
    # C++/CUDA loop: best=0; best_val=logits[0]; for a in 1..6: if logits[a] > best_val: ...
    def cpp_argmax(vals):
        best = 0
        best_val = vals[0]
        for a in range(1, len(vals)):
            if vals[a] > best_val:
                best_val = vals[a]
                best = a
        return best

    print(f"mid-NaN {row_mid_nan}:")
    print(f"  torch.argmax(cpu) = {int(torch.argmax(torch.tensor(row_mid_nan)))}")
    if torch.cuda.is_available():
        print(f"  torch.argmax(cuda) = {int(torch.argmax(torch.tensor(row_mid_nan, device='cuda')))}")
    print(f"  np.argmax          = {int(np.argmax(np.array(row_mid_nan, dtype=np.float32)))}")
    print(f"  C++/CUDA > loop    = {cpp_argmax(row_mid_nan)}")

    print(f"first-NaN {row_first_nan}:")
    print(f"  torch.argmax(cpu) = {int(torch.argmax(torch.tensor(row_first_nan)))}")
    print(f"  np.argmax          = {int(np.argmax(np.array(row_first_nan, dtype=np.float32)))}")
    print(f"  C++/CUDA > loop    = {cpp_argmax(row_first_nan)}")


def test_gumbel_truncation() -> None:
    section("Gumbel-Max truncation bounds (kGumbelEps = 1.0e-6f)")
    eps = np.float32(1.0e-6)
    g_lo = float(-np.log(-np.log(eps)))
    g_hi = float(-np.log(-np.log(np.float32(1.0) - eps)))
    print(f"float32 eps=1e-6 -> 1-eps={float(np.float32(1.0) - eps):.9f} -> Gumbel range = [{g_lo:.6f}, {g_hi:.6f}]")
    # Also check u=0.0 clamped to 1e-6 and u=1-2^-24 clamped to 1-1e-6
    u_max = np.float32(1.0 - 2.0**-24)
    print(f"max pcg64_numpy_float32 value = {float(u_max):.9f} (> 1-1e-6? {bool(u_max > np.float32(1.0) - eps)})")


def test_splitmix64_cell_correlation() -> None:
    section("A07-017: cuda_architecture_b_fixed_mlp.cu batched splitmix64 draw_index omits cell")
    MASK64 = (1 << 64) - 1

    def splitmix64(value: int) -> int:
        z = (value + 0x9E3779B97F4A7C15) & MASK64
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def counter_uniform(seed: int, draw_index: int) -> float:
        raw = splitmix64((seed + draw_index) & MASK64)
        mant = (raw >> 40) & 0xFFFFFF
        val = np.float32((np.float32(mant) + np.float32(0.5)) * np.float32(1.0 / 16777216.0))
        eps = np.float32(1.0e-6)
        if val < eps:
            val = eps
        elif val > np.float32(1.0) - eps:
            val = np.float32(1.0) - eps
        return float(val)

    # Exact formula from cuda_architecture_b_fixed_mlp.cu lines 253-260
    seed, rng_counter, row, cache_width, cache_index, action_count = 42, 0, 0, 1, 0, 7
    draws_cell0 = [
        counter_uniform(seed, rng_counter + (row * cache_width + cache_index) * action_count + a)
        for a in range(action_count)
    ]
    draws_cell1 = [
        counter_uniform(seed, rng_counter + (row * cache_width + cache_index) * action_count + a)
        for a in range(action_count)
    ]
    print(f"cell 0 draws (row=0): {[round(x, 6) for x in draws_cell0]}")
    print(f"cell 1 draws (row=0): {[round(x, 6) for x in draws_cell1]}")
    print(f"identical across cells = {draws_cell0 == draws_cell1}")


def test_pcg64_reference_match() -> None:
    section("PCG64 parity sanity check: cuda_architecture_b_pcg64.cuh vs NumPy PCG64")
    MASK64 = (1 << 64) - 1
    MASK128 = (1 << 128) - 1
    MULT = (2549297995355413924 << 64) | 4865540595714422341

    gen = np.random.PCG64(123456)
    st = gen.state["state"]
    state = st["state"]
    inc = st["inc"]
    has_u32 = gen.state["has_uint32"]
    u32buf = gen.state["uinteger"]
    np_vals = np.random.Generator(gen).random(6, dtype=np.float32)

    def cuda_raw64():
        nonlocal state
        state = (state * MULT + inc) & MASK128
        hi = (state >> 64) & MASK64
        lo = state & MASK64
        xs = hi ^ lo
        rot = (hi >> 58) & 63
        return xs if rot == 0 else ((xs >> rot) | (xs << ((64 - rot) & 63))) & MASK64

    def cuda_raw32():
        nonlocal has_u32, u32buf
        if has_u32:
            has_u32 = 0
            return u32buf
        r = cuda_raw64()
        u32buf = (r >> 32) & 0xFFFFFFFF
        has_u32 = 1
        return r & 0xFFFFFFFF

    c_vals = [float(np.float32(cuda_raw32() >> 8) * np.float32(2.0**-24)) for _ in range(6)]
    print(f"NumPy PCG64 float32: {np_vals.tolist()}")
    print(f"CUDA  PCG64 float32: {c_vals}")
    print(f"exact_match = {np_vals.tolist() == c_vals}")


if __name__ == "__main__":
    test_nan_action_selection_and_clamp()
    test_gumbel_truncation()
    test_splitmix64_cell_correlation()
    test_pcg64_reference_match()
