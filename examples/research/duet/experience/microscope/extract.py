"""Capture the selected lifetime from its founders and check the intact trajectory."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
NATIVE = Path("engine/perf/cuda_full_evolution_v2/native")
PREFIX = "3357073e08862f888383c7c2b950e5c692e5531525af493136326c3a66a9e4f6"
FRAME_HASH = "53643e9f11bf5052044b7dfbd4195e127d03ea14b25db82a2c25d6fe7e4d385e"
FIRST, LAST = 68380, 68430
FOCUS = {"tick": 68407, "uid": 204139, "site": 706}
COLUMNS = "uid site energy age width action fee intake endSite endEnergy health depth".split()
META = {"seed": 3710088572, "arm": "own32", "side": 32, "focus": FOCUS, "columns": COLUMNS}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def instrument(text, direct):
    # Three observers in a private host copy. No observer updates native state.
    changes = [
        ("            plan_winner[site] = std::numeric_limits<int>::max();\n        }", """
        if (microscope::included(tick)) {
            std::memcpy(microscope::view, row, kStateBytes);
            microscope::reading = true;
            microscope::writes = 0;
        }"""),
        ("        if (score > selected_score) {", """
        if (microscope::reading && ids[slot] == microscope::subject) {
            assert(microscope::writes == action);
            microscope::scores[microscope::writes++] = score;
        }"""),
        ("        commit_births_reference(", """
        if (microscope::reading) {
            assert(actions_taken && realized_intake);
            const auto* was_live = field<std::uint32_t>(microscope::view, kAliveWordsOffset);
            for (int j = 0; j < kCapacity; ++j) if (is_alive(was_live,j)) {
                microscope::actions[j] = actions_taken[j];
                microscope::amount[j] = realized_intake[j];
            }
            microscope::reading = false;
        }"""),
    ]
    for i, (needle, hook) in enumerate(changes):
        require(text.count(needle) == 1, f"capture site {i} missing or ambiguous")
        replacement = needle + hook if i == 0 else hook + "\n" + needle
        text = text.replace(needle, replacement)
    if direct:
        needle = "int next_energy = static_cast<int>(energy[slot]) - 1;"
        require(text.count(needle) == 1, "unexpected energy law")
        text = text.replace(needle, needle[:-1] + " - direct_fee[slot];")
    return text


def collect(direct=False, reference=None):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        # Keep the header tree and all #include paths relative to their original locations.
        src = root / HERE.relative_to(REPO) / "capture.cpp"
        src.parent.mkdir(parents=True)
        shutil.copyfile(HERE / src.name, src)
        for folder in (Path("examples/research"), NATIVE):
            for file in (REPO / folder).rglob("*.hpp"):
                dest = root / file.relative_to(REPO)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, dest)
        cu = NATIVE / "full_evolution_v2.cu"
        (root / cu).write_text(instrument((REPO / cu).read_text(), direct))
        binary = root / "capture"
        flags = ["-O2", "-DUPKEEP_DIRECT", "-ftrivial-auto-var-init=pattern"] if direct else ["-O3"]
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-DDUET_UNITS=2",
                        *flags, src, "-o", binary], check=True)
        path = root / "frames.ndjson"
        rows = subprocess.check_output([binary, path])
        require(len(rows.splitlines()) == 28 and sha256(rows).hexdigest() == PREFIX, "reference mismatch")
        if reference is not None:
            compare(rows, reference)
        with path.open() as file:
            data = dict(META, frames=[json.loads(line) for line in file])
        return data, rows


def compare(rows, reference):
    with reference.open("rb") as file:
        require(rows == b"".join(file.readline() for _ in range(28)), "thrift windows differ")


def encode(data):
    return (json.dumps(data, separators=(",", ":"), ensure_ascii=True) + "\n").encode("ascii")


def destination(site, action):
    y, x = divmod(site, 32)
    return {1: (y - 1) % 32 * 32 + x, 2: y * 32 + (x + 1) % 32,
            3: (y + 1) % 32 * 32 + x, 4: y * 32 + (x - 1) % 32}.get(action, site)


def transition(frame, expected=None):
    """Check one pre-action census and build the next one from its receipts."""
    food, waste, spoiled = (frame[key] for key in ("food", "waste", "spoiled"))
    for layer, cap in ((food, 65535), (waste, 4095), (spoiled, 1)):
        require(len(layer) == 1024 and all(type(v) is int and 0 <= v <= cap for v in layer),
                "invalid site layer")
    live, following, deaths, parents = {}, {}, {}, set()
    for r in frame["agents"]:
        require(len(r) == len(COLUMNS), "agent schema")
        uid, site, e, age, width, act, fee, take, end, balance, hp, depth = r
        require(uid > 0 and uid not in live and site in range(1024) and e > 0 and age >= 0
                and 0 <= depth <= width <= 6 and hp > 0 and 0 <= act < 7 and fee in (0, 1)
                and (width or not fee), "bad resident")
        require(end in (site, destination(site, act)), "bad move")
        if act == 5:
            require(min(food[site], 4) <= abs(take) <= min(food[site], 7)
                    and (not take or (take < 0) == bool(spoiled[site])), "invalid harvest")
        else:
            require(take == 0, "intake without gathering")
        live[uid] = site, e, age, width
        if balance is None:
            deaths[uid] = end
        else:
            require(balance > 0, "living balance")
            following[uid] = end, balance, age + 1, width
    require(0 < len(live) <= 512 and len({r[0] for r in live.values()}) == len(live), "occupancy")
    require(expected is None or live == expected, "broken tick continuity")
    require(len(frame["deaths"]) == len(deaths) and dict(frame["deaths"]) == deaths, "death records")
    for child, site, a, b, width in frame["births"]:
        require(child not in live and child not in following and 0 <= width <= 6 and 0 <= site < 1024
                and a != b and a in live and b in live and a in following and b in following
                and a not in parents and b not in parents, "birth records")
        parents.update((a, b))
        following[child] = site, 30, 0, width
    require(len(following) <= 512 and len({r[0] for r in following.values()}) == len(following),
            "post-action occupancy")
    for uid, _, e, _, _, act, fee, take, _, balance, *_ in frame["agents"]:
        if uid in parents:
            require(act == 0 and e - fee >= 60, "ineligible parent")
        if balance is not None and act not in (1, 2, 3, 4):
            require(balance == min(32767, e - fee + take - (act != 0)) - 15 * (uid in parents),
                    "energy accounting")
    return following


def verify(data):
    require(all(data.get(key) == value for key, value in META.items()), "world metadata")
    frames = data["frames"]
    require([f["tick"] for f in frames] == list(range(FIRST, LAST + 1)), "clock")
    expected = None
    recent = []
    for frame in frames:
        expected = transition(frame, expected)
        focus = frame["focus"]
        agent = next((r for r in frame["agents"] if r[0] == FOCUS["uid"]), None)
        require((focus is None) == (agent is None), "subject absent")
        if agent is None:
            recent = []
            continue
        recent = (recent + [agent[2]])[-3:]
        history, state, scores = (focus[k] for k in ("history", "state", "scores"))
        require(len(history) == len(state) == 3 and history[-len(recent):] == recent,
                "energy history")
        a, b, c = history
        require(state == [-c, c-b, a-b] and len(scores) == 7 and agent[5] == scores.index(max(scores)),
                "witness state or scores")
        if frame["tick"] == FOCUS["tick"]:
            require(agent[1:10] == [706, 47, 168, 3, 5, 0, 7, 706, 53] and history == [41, 47, 47]
                    and scores == [402, -1583, -129, -1254, -1540, 757, -1174], "selected witness")
    require(frames[FOCUS["tick"] - FIRST]["focus"] is not None, "missing witness")


def pack(data):
    raw = encode(data)
    compressed = gzip.compress(raw, compresslevel=9, mtime=0)
    require(gzip.decompress(compressed) == raw, "lossy compression")
    return raw, compressed


def check(directory, reference=None):
    rows = (directory / "world.raw").read_bytes()
    require(sha256(rows).hexdigest() == PREFIX, "wrong window rows")
    if reference is not None:
        compare(rows, reference)
    raw = gzip.decompress((directory / "frames.json.gz").read_bytes())
    require(sha256(raw).hexdigest() == FRAME_HASH, "unexpected frame digest")
    plain = directory / "frames.json"
    if plain.exists():
        require(plain.read_bytes() == raw, "compressed frames differ")
    data = json.loads(raw)
    verify(data)
    return data, rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--reference", type=Path, help="optionally compare 28 rows to thrift/world.raw")
    cli.add_argument("--check", action="store_true", help="check the existing extraction")
    cli.add_argument("--direct", action="store_true", help="also replay with the debit inside the kernel")
    args = cli.parse_args()
    base = args.directory
    if not args.check:
        base.mkdir(parents=True)
        data, rows = collect(reference=args.reference)
        verify(data)
        raw, compact = pack(data)
        require(sha256(raw).hexdigest() == FRAME_HASH, "frames differ from reference")
        (base / "world.raw").write_bytes(rows)
        (base / "frames.json").write_bytes(raw)
        (base / "frames.json.gz").write_bytes(compact)
    data, rows = check(base, args.reference)
    print("All 28 windows match, including hard window 4. SHA-256", PREFIX)
    frames = data["frames"]
    choices, births, deaths = (sum(len(f[k]) for f in frames)
                               for k in ("agents", "births", "deaths"))
    print(f"{len(frames)} frames, {choices:,} decisions, {births} births, {deaths} deaths.")
    print("Lossless JSON and gzip round trip. SHA-256 of JSON", FRAME_HASH)
    if args.direct:
        print("Replaying with the direct debit.", flush=True)
        alternate, ledger = collect(True, args.reference)
        require(ledger == rows and encode(alternate) == encode(data), "direct-debit replay differs")
        print("Direct debit reproduces all 28 windows and all 51 frames byte for byte.")


if __name__ == "__main__":
    main()
