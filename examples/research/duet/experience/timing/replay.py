"""Verify one of two selected 129,600-tick continuations from the native row."""
import argparse
from hashlib import sha256
from pathlib import Path
import tempfile

if __package__:
    from . import study
else:
    import study

HASH = {5: "da7b1a4b06e50071907ace33b8a4bc8a960a3b0431dc436b49adc21941e3b9a4",
        17: "8e315528d92d2b28eb41f470ae8501bb12b8b8e795bd1db3d0febe961f679fc3"}


def verify(path, index):
    if sha256(path.read_bytes()).hexdigest() != HASH[index]:
        raise ValueError("the 52 measurement rows differ")
    (key, data), = study.decode(path, [study.KEYS[index]], True)
    return data


def replay(path, index):
    key = study.KEYS[index]
    print("Selected after inspection among 24 established sources.")
    print("Native founder row, zero memory loci, constant input 1 instead of 32.")
    print("One simulation from seed", key[0], flush=True)
    study.run(path, [key], solo=True)
    data = verify(path, index)
    for name, part in [("source", 24), ("switch", 24), ("switch_parity", 4)]:
        row = data[name, part]
        print(f"At {row['start']+row['ticks']:,} steps, {row['active']} alive after "
              f"{row['born']:,} births. Longest ancestry {row['generations']:,}.")
    print("All 52 measurements verified. SHA-256", HASH[index])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--other", action="store_true", help="replay the second observed survivor")
    cli.add_argument("--out", type=Path, help="optionally save the 52 rows to a new CSV")
    args = cli.parse_args()
    index = 17 if args.other else 5
    if args.out:
        replay(args.out, index)
    else:
        with tempfile.TemporaryDirectory() as work:
            replay(Path(work)/"one.csv", index)
