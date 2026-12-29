"""Check the supplied scoring diagnostic. Optional native replay needs g++."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import subprocess
import tempfile

if __package__:
    from . import oracle
else:
    import oracle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
VARIANTS = HERE.parents[1] / "cuda" / "final" / "variants.py"
FLAGS = ["-std=c++20", "-fno-strict-aliasing", *runpy.run_path(str(VARIANTS))["VARIANTS"]["vector4"]]
BUILDS = [["-O3"], ["-O1", "-fsanitize=undefined", "-fno-sanitize-recover=all"]]


def require(test, label):
    if not test:
        raise ValueError(label)


def digest(payload):
    return sha256(payload).hexdigest()


def native():
    """Compare two CPU builds byte-for-byte, recording repository dependencies."""
    command = ["g++", *FLAGS]

    def read(cmd):
        return subprocess.check_output(cmd, cwd=HERE, timeout=120)

    deps = read([*command, "-MM", "probe.cpp"]).decode().replace("\\\n", " ")
    paths = {(HERE / name).resolve() for name in deps.split()[1:]}
    paths.update([VARIANTS, oracle.ORACLE, HERE / "oracle.py", HERE / "verify_horizon.py"])
    names = sorted(str(path.relative_to(ROOT)) for path in paths)
    with tempfile.TemporaryDirectory(prefix="duet-horizon-") as directory:
        outputs = []
        for i, flags in enumerate(BUILDS):
            binary = Path(directory) / f"probe-{i}"
            read([*command, *flags, "probe.cpp", "-o", binary])
            outputs.append(read([binary]))
    require(outputs[0] == outputs[1], "native builds differ")
    return outputs[0], names


def reconstruct():
    """Derive every published row independently of the C++ results."""
    examples = list(oracle.examples())
    witnesses = [x for x in examples if x[0] == "witness"]
    startup = 7 * sum(age + 1 for age in range(7))
    rows = [*witnesses, ("startup", startup)]
    for w, gap, alt, n, state, vector, action in oracle.sweep():
        require(0 <= action <= vector <= state <= n, "nested counts")
        if gap >= w or (alt and w == 3 and gap == 2):
            require(state == 0, "window exceeded")
        rows.append(("pairs", w, gap, alt, n, state, vector, action))
    rows.extend(x for x in examples if x[0] == "response")
    rows.extend(("food", *x) for x in oracle.food())
    return "".join(" ".join(map(str, row)) + "\n" for row in rows).encode("ascii")


def receipt(payload, names):
    sources = {}
    for name in names:
        source = (ROOT / name).resolve()
        require(source.is_file() and source.is_relative_to(ROOT), "source path")
        sources[name] = digest(source.read_bytes())
    return dict(schema="duet-horizon-v1", route="vector4-host-reference",
                environment="Linux x86_64", device_execution=False,
                compiler="g++", flags=FLAGS, builds=BUILDS,
                source_sha256=sources, output_sha256=digest(payload))


def verify(replay=False):
    data = (HERE / "records.txt").read_bytes()
    record = (HERE / "receipt.json").read_bytes()
    expected = json.loads(record)
    if replay:
        output, names = native()
        require(output == data, "native output differs")
    else:
        names = list(expected["source_sha256"])
    generated = json.dumps(receipt(data, names), indent=2, sort_keys=True) + "\n"
    require(record == generated.encode(), "receipt mismatch")
    require(reconstruct() == data, "Independent reconstruction disagrees")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native", action="store_true", help="recompile and execute both local host probes")
    opts = cli.parse_args()
    verify(opts.native)
    print("All recorded rows match the Python reconstruction.")
    if opts.native:
        print("Both C++ builds matched. No world transitions or device calls.")
