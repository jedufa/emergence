#!/usr/bin/env python3
"""Repro A06-005: genome_upgrade_v2 memory_dimension=64 bucket truncation bias.

Sweeps memory_q10 in [-1024, 1024] through BOTH:
1. Python `engine/evolution/genome_upgrade_v2.py:project_runtime_traits_v1`
2. Host C++ compilation of `engine/perf/genome_upgrade_v2_q10_v1.cuh:project_runtime_traits_v1`
"""

from __future__ import annotations

from collections import Counter
import json
import tempfile
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "engine"))

from evolution.genome_upgrade_v2 import (  # noqa: E402
    GenomeUpgradeV2ExpressionV1,
    project_runtime_traits_v1,
)

SCRATCH = Path(tempfile.mkdtemp(prefix="audit-"))
SCRATCH.mkdir(parents=True, exist_ok=True)


def python_sweep() -> dict[str, object]:
    counts: Counter[int] = Counter()
    buckets: dict[int, list[int]] = {}
    for mem_q10 in range(-1024, 1025):
        pheno = (0,) * 9 + (mem_q10,)
        expr = GenomeUpgradeV2ExpressionV1(
            products_q10=(0,) * 10,
            phenotypes_q10=pheno,
            allele_products_q10=((0,) * 10, (0,) * 10),
            expression_cost_q10=0,
            active_product_count=0,
            saturated_product_count=0,
            regulator_nodes_q10=(0,) * 4,
            epistatic_delta_q10=(0,) * 10,
            regulatory_cost_q10=0,
            active_regulator_count=0,
            active_regulatory_edge_count=0,
            developmental_stage="adult",
        )
        proj = project_runtime_traits_v1(expr)
        d = int(proj.memory_dimension)
        counts[d] += 1
        buckets.setdefault(d, []).append(mem_q10)
    return {
        "total_values": 2049,
        "counts": {str(k): counts[k] for k in sorted(counts)},
        "ranges": {str(k): [min(v), max(v)] for k, v in sorted(buckets.items())},
        "dim_64_fraction": counts[64] / 2049.0,
        "dim_0_fraction": counts[0] / 2049.0,
    }


def cpp_sweep() -> dict[str, object]:
    hdr = REPO_ROOT / "engine/perf/genome_upgrade_v2_q10_v1.cuh"
    cpp_path = SCRATCH / "gv2_mem_ladder.cpp"
    bin_path = SCRATCH / "gv2_mem_ladder"
    cpp_code = f"""
#include <cstdio>
#include <map>
#include "{hdr}"

int main() {{
    std::map<int64_t, int> counts;
    std::map<int64_t, int> lo, hi;
    for (int64_t mem = -1024; mem <= 1024; ++mem) {{
        eiel::genome_upgrade_v2_q10_v1::ExpressionV1 expr{{}};
        expr.phenotypes[9] = mem;
        const auto rt = eiel::genome_upgrade_v2_q10_v1::project_runtime_traits_v1(expr);
        const int64_t d = rt.memory_dimension;
        if (counts[d] == 0) {{ lo[d] = mem; hi[d] = mem; }}
        else {{ if (mem < lo[d]) lo[d] = mem; if (mem > hi[d]) hi[d] = mem; }}
        counts[d] += 1;
    }}
    printf("{{\\"counts\\": {{");
    bool first = true;
    for (const auto& kv : counts) {{
        printf("%s\\"%lld\\": %d", first ? "" : ", ", (long long)kv.first, kv.second);
        first = false;
    }}
    printf("}}, \\"ranges\\": {{");
    first = true;
    for (const auto& kv : counts) {{
        printf("%s\\"%lld\\": [%d, %d]", first ? "" : ", ", (long long)kv.first, lo[kv.first], hi[kv.first]);
        first = false;
    }}
    printf("}}}}\\n");
    return 0;
}}
"""
    cpp_path.write_text(cpp_code, encoding="utf-8")
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-x", "c++", str(cpp_path), "-o", str(bin_path)],
        check=True,
    )
    proc = subprocess.run([str(bin_path)], check=True, capture_output=True, text=True)
    return json.loads(proc.stdout)


def main() -> None:
    res = {
        "python": python_sweep(),
        "cuda_header_host_cpp": cpp_sweep(),
    }
    res["python_matches_cuda_header"] = (
        res["python"]["counts"] == res["cuda_header_host_cpp"]["counts"]
        and res["python"]["ranges"] == res["cuda_header_host_cpp"]["ranges"]
    )
    out_path = Path(__file__).resolve().parent / "repro_genome_upgrade_v2_memory_ladder.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
