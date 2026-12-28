"""Print recorded measurements without requiring any original survey data."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", nargs="?", type=Path,
                        default=Path(__file__).with_name("measurements.json"))
    args = parser.parse_args()
    saved = json.loads(args.result.read_text())
    print("Unpaced medians (summary replay only)")
    print("profile   reader  fsync-every   starts/s     rows/s  input MB/s")
    for x in saved["summary"]:
        if not x["target"]:
            print(f"{x['profile']:9s} {x['reader']:7s} {x['sync']:11} "
                  f"{x['median_entries_s']:10.0f} {x['median_rows_s']:10.0f} {x['median_input_MB_s']:11.2f}")
    print("\nPaced from intended arrival to acknowledgement (ms). 0 sync means RAM only.")
    print("profile   reader  sync  burst    Mt/s   clean    p99 med   p99 max   max tail  peak queue  stalls")
    for x in saved["summary"]:
        if x["target"]:
            print(f"{x['profile']:9s} {x['reader']:7s} {x['sync']:4} {x['group']:6} "
                  f"{x['target']/1e6:7.1f}    {x['clean_trials']}/{x['trials']} "
                  f"{x['median_p99_ms']:10.2f} {x['worst_p99_ms']:9.2f} {x['worst_drain_ms']:10.2f} "
                  f"{x['peak_ring']:11} {x['blocked']:7}")


if __name__=="__main__":
    main()
