"""Read the completed hardware return ZIP locally. No GPU, simulator or network."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import zipfile

PIN = "d7e50b38945334493b38a566a4b4ef49b6c47cee2e055d24ab73ee1f3b2abeb9"


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"]*len(headers)) + " |",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows]]


def ratios(seq):
    return " / ".join(f"{r:.3f}×" for r in seq) if seq else "—"


def num(v, scale=1, digits=2):
    return "—" if v is None else f"{v/scale:,.{digits}f}"


def section(data, stage):
    labels = defaultdict(list)
    for m in data["measurements"]:
        if m["label"].startswith(stage+"-r"):
            labels[m["variant"],m["budget_mib"]].append(m)
    expected = data["comparisons"][stage]
    if set(labels) != {(q["variant"],q["budget_mib"]) for q in expected}:
        raise ValueError(f"{stage} configuration mismatch")
    control = labels["all",768]
    pin = PIN if stage=="full" else control[0]["output_sha256"]
    if stage=="full" and pin!=data["pinned_full_csv"]:
        raise ValueError("unrecognized historical pin")
    rows = []
    baseline = labels.get(("baseline",0),[])
    default = control[0]
    for q in expected:
        name, cap = q["variant"],q["budget_mib"]
        series = labels[name,cap]
        if len(series)!=data["options"]["repeats"]:
            raise ValueError(f"{name} incomplete pairs")
        for i,m in enumerate(series):
            if (m["label"] != f"{stage}-r{i}-{name}-{cap}m" or m["seconds"]<=0 or
                    m["output_sha256"]!=pin or m["plan_sha256"]!=default["plan_sha256"] or
                    m["k"]!=64 or m["width"]!=default["width"] or
                    (name!="baseline" and m["executed_ticks"]!=default["executed_ticks"])):
                raise ValueError("inconsistent measurements in "+stage)
        times = [r["seconds"] for r in series]
        if times!=q["samples_s"] or median(times)!=q["seconds"]:
            raise ValueError("timing mismatch")
        pairs = [m["seconds"]/t for m,t in zip(control,times)]
        prior = [m["seconds"]/t for m,t in zip(baseline,times)]
        if pairs!=q["paired_vs_all"] or prior!=q.get("paired_vs_baseline",[]):
            raise ValueError("ratio mismatch")
        sm = series[0].get("stream",{}).get("development_blocks_per_sm","—")
        rate = median(r["executed_ticks"]/r["seconds"] for r in series)
        tps = median(r["logical_tps"] for r in series)
        dev = None if name=="baseline" else median(r["physical_dev_tps"] for r in series)
        memory = max(r["peak_explicit_bytes"] for r in series)
        rows.append([name,cap or "—",sm," / ".join(num(t,digits=3) for t in times),
                     ratios(pairs),num(rate,digits=0),num(dev,digits=0),num(tps,digits=0),num(memory,2**20,1)])
        if baseline:
            rows[-1].append(ratios(prior))
    heads = ["Runner","Cap MiB","Dev blocks/SM","Wall s","vs all 768","Physical/s","Dev/s","Logical/s","Peak MiB"]
    return table(heads+(["vs baseline"] if baseline else []),rows)


def profiles(data):
    profile = data.get("dense_profile", {})
    lines = ["## Separate Nsight runs", "", "Collection status is `"+profile.get("status","not requested")+"`.", ""]
    rows = []
    for launch in profile.get("launches", []):
        if not launch.get("metrics"):
            continue
        def read(name):
            values = [m["value"] for m in launch["metrics"] if m["metric"]==name]
            if len(values)!=1:
                return "—"
            try:
                return num(float(str(values[0]).replace(",", "")))
            except ValueError:
                return "—"
        rows.append([launch["variant"],launch["phase"],launch["skip"],
                     read("sm__warps_active.avg.pct_of_peak_sustained_active"),
                     read("smsp__issue_active.avg.pct_of_peak_sustained_active"),
                     read("gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"),
                     read("smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"),
                     read("smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio"),
                     "yes" if launch.get("pool_count_verified") else "unverified"])
    if rows:
        lines.extend(table(["Runner","Phase","Skip","Occupancy %","Issue %","DRAM %","Long scoreboard","Barrier","Pool verified"],rows))
        lines.extend(["","The stall columns show warp cycles per issued instruction. Each profile is one selected launch."])
    return lines


def render(data):
    if data["schema"]!="duet_final_benchmark_v1" or data["status"] not in ("complete","screen_only"):
        raise ValueError("incomplete or unknown report, preserve the original diagnostic ZIP")
    gpu = data["gpu"]
    lines = ["# Duet GPU results", "", f'{gpu["name"]} with {gpu["memory.total"]} MiB. '
             f'Each executable matched {data["historical_matches_per_variant"]} archived rows.', ""]
    if "full" in data["comparisons"]:
        winner = data["comparisons"]["full"][0]
        if winner!=data["winner"]:
            raise ValueError("inconsistent full winner")
        lines.extend([f'**Lowest median wall time** was {winner["seconds"]:.3f} s with '
                      f'`{winner["variant"]}`' + (f' at {winner["budget_mib"]} MiB.' if winner["budget_mib"] else "."), ""])
    if "assessment" in data:
        selected, assessment = data["selected_before_confirmation"],data["assessment"]
        lines.extend([f'The new runner selected for confirmation was `{selected["variant"]}` at {selected["budget_mib"]} MiB.',
                      f'Its slowest paired speed ratio against all tested control settings in the assessment was '
                      f'{assessment["slowest_ratio_vs_all"]:.3f}×. A value above 1 favors this runner.', "",
                      "The full runs and then the independent confirmation gave these speed ratios.", "",
                      *table(["Reference","Paired speed ratios"],[
                          [f'Best full all cap ({selected["tuned_all_budget_mib"]} MiB)',ratios(assessment["paired_vs_tuned_all"])],
                          ["all at candidate cap",ratios(assessment["paired_vs_same_budget_all"])]]), ""])
        hit = assessment.get("full_10x_every_pair")
        if hit is not None:
            lines.extend(["The selected candidate "+("met" if hit else "missed")+
                          " the requirement of 10× wall speedup in **every** fresh full baseline pair.", ""])
    lines.extend(["All rates count world ticks per second. Physical counts each executed tick once. "
                  "Logical counts shared development for every result. Dev uses only the development CUDA event time. "
                  "Peak covers explicit GPU buffers. Blocks per SM are runtime predictions. A dash indicates missing or inapplicable data.", ""])
    for stage,title in [("full","8,192 pinned results"),("confirmation","8,190 independent results"),
                        ("capacity","Pool capacity"),("dense","Populated worlds")]:
        if stage in data["comparisons"]:
            lines.extend(["## "+title,"",*section(data,stage),""])
    lines.extend(profiles(data))
    lines.extend(["","Engineering measurements only. No campaign or deployment change is authorized by this report.",""])
    return "\n".join(lines)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    with zipfile.ZipFile(parser.parse_args().archive) as z:
        print(render(json.loads(z.read("diagnostic.json"))))
