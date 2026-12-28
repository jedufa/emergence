"""Separate Linux host only. Check shuffled cooperative segments of archived case 0."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import argparse
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from check_host import HERE, CUDA, FLAGS, VARIANTS, LANES, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True)
    archive = json.loads((CUDA / "archive.json").read_bytes())["results"][0]
    required = (archive["row"]+"\n").encode()
    if not archive["passed"]:
        raise RuntimeError("archive does not contain a passed row")
    ref = root / "reference.o"
    run([*FLAGS, *LANES, "-c", CUDA / "reference.cpp", "-o", ref])

    def check(name):
        out = root / name
        run([*FLAGS, *LANES, *VARIANTS[name], HERE / "stress/windows.cpp", ref, "-o", out])
        result = subprocess.run([out],capture_output=True,timeout=900)
        (root / (name+".txt")).write_bytes(result.stdout+result.stderr)
        if result.returncode or result.stdout!=required:
            raise RuntimeError(name+" archived window test failed "+result.stderr.decode())
        print(name, result.stderr.decode().strip(), "exact", flush=True)
        return name, result.stderr.decode().strip()

    with ThreadPoolExecutor(args.jobs) as pool:
        report = dict(pool.map(check,dict.fromkeys(args.variants)))
    (root/"segments.json").write_text(json.dumps(dict(output_sha256=sha256(required).hexdigest(),
                                                        variants=report),indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    main()
