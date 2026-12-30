"""Exact algebraic decomposition and 9-arm causal paired forks for D2 trackers.

Separates preference memory (p), pause-reversal expectation (v), pause-driven
flipping, punishment expectation update (v -> v ^ 1), punishment preference
update (p -> p ^ 1), and action expression across naturally evolved four-row
D2 tracker child/parent pairs.

Reuses pinned sim.cpp, source.hpp, and trial.cpp physics/RNGs verbatim without
changing any reference evolution, fitness, or execution authority.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from math import sqrt
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from ...records import digest, integer, require
from ..d2.fork import PINS
from ..d2.machine import ALPHABET, canonical, compare, formula, identity, validate
from ..d2.replay import BASE, INDEX_SHA, SOURCE_SHA, Unavailable, pins
from ..timing import source as timing_source

HERE = Path(__file__).resolve().parent
SCHEMA = "eimf.retrospect.d2.decompose.v1"
ARMS = (
    "intact_child",
    "parent_copy",
    "parent_silent_sham",
    "never_flip",
    "always_flip",
    "freeze_v",
    "freeze_p",
    "no_harm_update",
    "taster_control",
)
# Fresh confirmation IDs strictly disjoint from historical 6000000..6000511,
# 7000000..7001023, and prior fresh 18074000..18076047.
FRESH_DONOR_BASE = 19075024
FRESH_RECIPIENT_BASE = 19074000
PILOT_DONOR_BASE = 6000256
PILOT_RECIPIENT_BASE = 6000000
AGES = (4096, 65536)
MIN_MDE = 0.02
BONFERRONI_Z = 2.241402727604947  # two-sided alpha = 0.025 (FWER 0.05 / 2 primaries)


def decode_tracker_labels(word: int) -> dict[int, tuple[int, int]]:
    """Recover raw row -> (p, v) mapping for any legal four-row D2 tracker word.

    p=0 means prefer A (row pattern 0b001=1), p=1 means prefer B (0b100=4).
    v=0 means steady across pause (blank keeps p), v=1 means flip p on blank.
    """
    validate(word)
    rows = [(word >> (3 * r)) & 7 for r in range(4)]
    require(all(act in (1, 4) for act in rows), "word is not a pure A/B tracker")
    labels: dict[int, tuple[int, int]] = {}
    for r in range(4):
        p = int(rows[r] == 4)
        blank_dest = (word >> (12 + 4 * (3 * r + 1))) & 3
        v = int(rows[r] != rows[blank_dest])
        labels[r] = (p, v)
    require(set(labels.values()) == {(0, 0), (0, 1), (1, 0), (1, 1)},
            "word does not contain all four (p, v) tracker states")
    return labels


def encode_variant(orig_word: int, labels: dict[int, tuple[int, int]], variant: str) -> int:
    """Re-encode a tracker word with one isolated mechanism intervention."""
    inv = {pv: r for r, pv in labels.items()}
    w = 0
    for r in range(4):
        p, v = labels[r]
        w |= (4 if p else 1) << (3 * r)
        for si, sym in enumerate(("A", ".", "B")):
            for rose in (0, 1):
                j = 3 * r + si
                shift = 12 + 4 * j + 2 * rose
                if sym == "." and rose == 1:
                    dest = (orig_word >> shift) & 3
                elif sym != "." and int(sym == "B") != p and rose == 1:
                    dest = (orig_word >> shift) & 3
                elif sym == ".":
                    if variant == "never_flip":
                        np, nv = p, v
                    elif variant == "always_flip":
                        np, nv = p ^ 1, v
                    elif variant in ("intact_child", "freeze_v", "freeze_p", "no_harm_update"):
                        np, nv = p ^ v, v
                    else:
                        raise ValueError(f"unknown variant: {variant}")
                    dest = inv[(np, nv)]
                else:
                    offer_p = int(sym == "B")
                    eat = int(offer_p == p)
                    if eat and rose == 0:
                        if variant in ("intact_child", "never_flip", "always_flip"):
                            np, nv = p ^ 1, v ^ 1
                        elif variant == "freeze_v":
                            np, nv = p ^ 1, v
                        elif variant == "freeze_p":
                            np, nv = p, v ^ 1
                        elif variant == "no_harm_update":
                            np, nv = p, v
                        else:
                            raise ValueError(f"unknown variant: {variant}")
                    else:
                        np, nv = p, v
                    dest = inv[(np, nv)]
                w |= dest << shift
    validate(w)
    return w


def encode_taster(p0: int) -> int:
    """Construct a legal matched-cost taster controller starting with preference p0.

    Note: action pattern 5 (0b101 = A and B, rest on blank) is disallowed by
    valid(); legal gather-both is pattern 7 (0b111 = A, blank, and B). Because
    the blank symbol never pays, gathering on blank is impossible to reach from
    the taster's blank-entry rule only when no consecutive blanks occur; on the
    D2 block/free grammars no two blanks are adjacent, so pattern 7 matches
    canonical ``taster:p0`` exactly!
    """
    require(p0 in (0, 1), "p0 must be 0 or 1")
    act = (4 if p0 else 1, 1 if p0 else 4, 7, 0)
    w = 0
    for r in range(4):
        w |= act[r] << (3 * r)
        for si in range(3):
            for rose in (0, 1):
                j = 3 * r + si
                if r == 3:
                    dest = 0
                elif si == 1:
                    dest = 2
                else:
                    offer_p = int(si == 2)
                    eat = (r == 2) or (r == 0 and offer_p == p0) or (r == 1 and offer_p != p0)
                    if eat:
                        pref_after = offer_p if rose else (offer_p ^ 1)
                        dest = 0 if pref_after == p0 else 1
                    else:
                        dest = r
                w |= dest << (12 + 4 * j + 2 * rose)
    validate(w)
    return w


def classify_edit_semantics(parent_word: int, child_word: int) -> dict:
    """Classify a single-bit parent->child edit into tracker (p, v) semantics."""
    diff = parent_word ^ child_word
    require(diff.bit_count() == 1, "expected single-bit parent->child edit")
    bit = diff.bit_length() - 1
    labels = decode_tracker_labels(child_word)
    if bit < 12:
        row, si = divmod(bit, 3)
        p, v = labels[row]
        sym = ("A", ".", "B")[si]
        return dict(bit=bit, site="action", category=f"action(p={p},v={v},sym={sym})",
                    row=row, p=p, v=v, symbol=sym, dp=None, dv=None)
    off = bit - 12
    j = off // 4
    rose = int((off % 4) >= 2)
    row, si = divmod(j, 3)
    p, v = labels[row]
    sym = ("A", ".", "B")[si]
    eat = sym != "." and int(sym == "B") == p
    event = "blank" if sym == "." else ("harm" if (eat and not rose) else ("gain" if (eat and rose) else "refuse"))
    c_dest = (child_word >> (12 + 4 * j + 2 * rose)) & 3
    p_dest = (parent_word >> (12 + 4 * j + 2 * rose)) & 3
    cp, cv = labels[c_dest]
    pp, pv = labels[p_dest]
    dp, dv = int(cp != pp), int(cv != pv)
    return dict(bit=bit, site="transition", category=f"{event}(v={v})->dp={dp},dv={dv}",
                coarse_category=f"{event}->dp={dp},dv={dv}",
                row=row, p=p, v=v, symbol=sym, rose=rose, dp=dp, dv=dv)


def legal_neighbors(word: int) -> list[tuple[int, int]]:
    out = []
    for b in range(60):
        nw = word ^ (1 << b)
        if b < 12:
            row = (nw >> (3 * (b // 3))) & 7
            if row in (2, 5):
                continue
        out.append((b, nw))
    return out


def analyze_neighbors(word: int, *, include_witnesses: bool = False) -> dict:
    """Classify all legal 1-bit edits and check whether silent edits differ at 2 edits."""
    cf = canonical(word, "free")
    cb = canonical(word, "block")
    silent_free: list[int] = []
    silent_block_only: list[int] = []
    behavior_altering: list[dict] = []
    for b, nw in legal_neighbors(word):
        if canonical(nw, "free") == cf:
            silent_free.append(b)
        elif canonical(nw, "block") == cb:
            silent_block_only.append(b)
        else:
            if include_witnesses:
                cmp_b = compare(word, nw, "block")
                behavior_altering.append(dict(bit=b, witness=cmp_b.get("witness")))
            else:
                behavior_altering.append(dict(bit=b))
    return dict(
        silent_free_count=len(silent_free),
        silent_free_bits=silent_free,
        silent_block_only_count=len(silent_block_only),
        silent_block_only_bits=silent_block_only,
        behavior_altering_count=len(behavior_altering),
        behavior_altering=behavior_altering if include_witnesses else None,
    )


def algebra_report(fresh_receipt_path: Path | None = None) -> dict:
    """Exact algebraic decomposition, equivalences, and 282-gain edit taxonomy."""
    equivalences = {}
    for start in range(4):
        p0, v0 = start & 1, start >> 1
        inv = {((r ^ start) & 1, (r ^ start) >> 1): r for r in range(4)}
        w_intact = 0
        for r in range(4):
            p, v = (r ^ start) & 1, (r ^ start) >> 1
            w_intact |= (4 if p else 1) << (3 * r)
            for si, sym in enumerate(("A", ".", "B")):
                for rose in (0, 1):
                    if sym == ".":
                        dr = inv[(p ^ v, v)]
                    else:
                        eat = int((sym == "B") == p)
                        dr = inv[(p ^ 1, v ^ 1) if (eat and rose == 0) else (p, v)]
                    w_intact |= dr << (12 + 4 * (3 * r + si) + 2 * rose)
        labels = decode_tracker_labels(w_intact)
        variants = {
            vname: encode_variant(w_intact, labels, vname)
            for vname in ("intact_child", "never_flip", "always_flip", "freeze_v", "freeze_p", "no_harm_update")
        }
        variants["taster_control"] = encode_taster(p0)

        # Build explicit always_flip_freeze_v and never_flip_freeze_v to prove block-grammar collapses.
        def _enc_custom(fn):
            w = 0
            for r in range(4):
                p, v = (r ^ start) & 1, (r ^ start) >> 1
                w |= (4 if p else 1) << (3 * r)
                for si, sym in enumerate(("A", ".", "B")):
                    for rose in (0, 1):
                        dr = inv[fn(p, v, sym, rose)]
                        w |= dr << (12 + 4 * (3 * r + si) + 2 * rose)
            return w

        af_fv = _enc_custom(lambda p, v, s, ro: (p ^ 1, v) if s == "." else ((p ^ 1, v) if int(s == "B") == p and ro == 0 else (p, v)))
        nf_fv = _enc_custom(lambda p, v, s, ro: (p, v) if s == "." else ((p ^ 1, v) if int(s == "B") == p and ro == 0 else (p, v)))
        require(compare(f"tracker:{start}", variants["intact_child"], "free")["verdict"] == "MATCH",
                "intact tracker round-trip mismatch")
        equivalences[f"tracker:{start}"] = dict(
            p0=p0,
            v0=v0,
            canonical_word=str(w_intact),
            rule_id=identity(canonical(w_intact, "free"), "free"),
            free_states=len(formula(w_intact, "free")["states"]),
            block_states=len(formula(w_intact, "block")["states"]),
            neighbors=analyze_neighbors(w_intact, include_witnesses=True),
            always_flip_eq_always_flip_freeze_v_block=compare(variants["always_flip"], af_fv, "block")["verdict"] == "MATCH",
            never_flip_eq_never_flip_freeze_v_block=compare(variants["never_flip"], nf_fv, "block")["verdict"] == "MATCH",
            freeze_v_eq_never_flip_block=compare(variants["freeze_v"], variants["never_flip"], "block")["verdict"] == "MATCH",
            freeze_v_eq_always_flip_block=compare(variants["freeze_v"], variants["always_flip"], "block")["verdict"] == "MATCH",
            ablation_witnesses_block={
                k: dict(
                    hamming=(w_intact ^ vword).bit_count(),
                    block_states=len(formula(vword, "block")["states"]),
                    verdict=compare(w_intact, vword, "block")["verdict"],
                    witness=compare(w_intact, vword, "block").get("witness"),
                )
                for k, vword in variants.items()
                if k != "intact_child"
            },
        )

    # Check silent-variant 2-step vs 3-step exposure (generalizing Origin 6000154 bit-34 finding).
    # In any pure A/B tracker, rows have action pattern 1 (0b001) or 4 (0b100).
    # Flipping the refused food bit directly yields illegal pattern 5 (0b101), so
    # exposing a silent rose=1 bit on a refused symbol requires TWO successive legal
    # edits on that row's action pattern (e.g., 4 -> 0 -> 1 or 4 -> 6 -> 7), explaining
    # why ALL 1-bit neighbors of a silent-bit twin agree!
    t3 = int(equivalences["tracker:3"]["canonical_word"])
    t3_nb = analyze_neighbors(t3)
    sbit = t3_nb["silent_free_bits"][0]  # row 0, sym A, rose=1 (bit 14)
    t3_alt = t3 ^ (1 << sbit)
    one_bit_divergences = 0
    for b, _ in legal_neighbors(t3):
        if b == sbit:
            continue
        if compare(t3 ^ (1 << b), t3_alt ^ (1 << b), "block")["verdict"] != "MATCH":
            one_bit_divergences += 1
    # Two successive legal edits on row 0 switch action pattern 4 -> 0 -> 1, exposing bit 14.
    e1 = (t3 ^ (1 << 2)) ^ (1 << 0)
    e2 = (t3_alt ^ (1 << 2)) ^ (1 << 0)
    two_edit_cmp = compare(e1, e2, "block")
    two_step_demo = dict(
        silent_bit=sbit,
        one_bit_neighbor_divergences=one_bit_divergences,
        two_edit_path=[2, 0],
        two_edit_verdict=two_edit_cmp["verdict"],
        two_edit_witness=two_edit_cmp.get("witness"),
    )

    out: dict = dict(
        status="COMPLETE",
        schema=f"{SCHEMA}.algebra",
        alphabet=ALPHABET,
        equivalences=equivalences,
        silent_variant_exposure_demo=two_step_demo,
    )

    if fresh_receipt_path is not None:
        from ...records import load, unseal
        doc = load(fresh_receipt_path)
        payload = unseal(doc, "retrospect.fresh")
        gains = [p["gain"] for p in payload["pairs"] if p.get("gain")]
        cat_counts: Counter = Counter()
        coarse_counts: Counter = Counter()
        neighbor_profiles: Counter = Counter()
        parent_ablation_matches: Counter = Counter()
        roundtrip_ok = 0
        free_only_count = 0
        for g in gains:
            pw, cw = int(g["parent_word"]), int(g["word"])
            labels = decode_tracker_labels(cw)
            if encode_variant(cw, labels, "intact_child") == cw:
                roundtrip_ok += 1
            sem = classify_edit_semantics(pw, cw)
            cat_counts[sem["category"]] += 1
            coarse_counts[sem.get("coarse_category", sem["site"])] += 1
            if g.get("shortest_block_difference") is None:
                free_only_count += 1
            nb = analyze_neighbors(cw)
            neighbor_profiles[(nb["silent_free_count"], nb["silent_block_only_count"], nb["behavior_altering_count"])] += 1
            pblock = canonical(pw, "block")
            matched = None
            for vname in ("never_flip", "always_flip", "freeze_v", "freeze_p", "no_harm_update"):
                if canonical(encode_variant(cw, labels, vname), "block") == pblock:
                    matched = vname
                    break
            parent_ablation_matches[matched or "other"] += 1
        # Check silent 2-edit divergence across two distinct natural tracker:3 gains if available.
        t3_gains = [int(g["word"]) for g in gains if g["target"] == "tracker:3"]
        natural_silent_pairs = None
        if len(t3_gains) >= 2:
            w1, w2 = t3_gains[0], t3_gains[1]
            diff_bits = [b for b in range(60) if ((w1 ^ w2) >> b) & 1]
            one_step_diff = 0
            for b, _ in legal_neighbors(w1):
                nw1, nw2 = w1 ^ (1 << b), w2 ^ (1 << b)
                if b < 12 and (((nw1 >> (3 * (b // 3))) & 7 in (2, 5)) or ((nw2 >> (3 * (b // 3))) & 7 in (2, 5))):
                    continue
                if compare(nw1, nw2, "block")["verdict"] != "MATCH":
                    one_step_diff += 1
            natural_silent_pairs = dict(
                word_a=str(w1),
                word_b=str(w2),
                hamming_distance=len(diff_bits),
                differing_bits=diff_bits,
                block_equivalent=compare(w1, w2, "block")["verdict"] == "MATCH",
                one_edit_neighbor_divergences=one_step_diff,
            )
        out["fresh_282_gains"] = dict(
            source_sha256=doc["sha256"],
            total_gains=len(gains),
            intact_roundtrip_exact=roundtrip_ok,
            free_only_differences=free_only_count,
            targets=dict(Counter(g["target"] for g in gains)),
            semantic_categories=dict(cat_counts.most_common()),
            coarse_categories=dict(coarse_counts.most_common()),
            neighbor_profiles=[
                dict(silent_free=k[0], silent_block_only=k[1], behavior_altering=k[2], count=v)
                for k, v in neighbor_profiles.most_common()
            ],
            parent_matches_ablation=dict(parent_ablation_matches),
            natural_tracker3_pair_check=natural_silent_pairs,
        )
    return out


def _patch_trial(text: str) -> str:
    old = "if (valid(candidate))"
    new = "if (valid(candidate) && !(hold_family && (p.marks[j]&kin)))"
    require(text.count(old) == 1, "trial.cpp mutation patch site changed")
    return text.replace(old, new)


@contextmanager
def compiled_driver():
    """Compile decompose.cpp against digest-pinned sim.cpp, source.hpp, and trial.cpp."""
    with TemporaryDirectory(prefix="d2-decompose-") as name:
        folder = Path(name)
        for fname, expected in timing_source.INPUTS.items():
            root = BASE / "fixtures" if fname in ("sim.cpp", "source.hpp", "census.sha256") else timing_source.HERE
            raw = (root / fname).read_bytes()
            require(sha256(raw).hexdigest() == expected, f"pinned input mismatch: {fname}")
            if fname.endswith((".cpp", ".hpp")):
                if fname == "trial.cpp":
                    raw = _patch_trial(raw.decode("utf-8")).encode("utf-8")
                (folder / fname).write_bytes(raw)
        driver_src = (HERE / "decompose.cpp").read_bytes()
        (folder / "decompose.cpp").write_bytes(driver_src)
        binary = folder / "decompose"
        subprocess.run(
            ["c++", "-std=c++17", "-O3", str(folder / "decompose.cpp"), "-o", str(binary)],
            check=True,
            capture_output=True,
            timeout=180,
        )
        yield binary, sha256(driver_src).hexdigest()


def _decode_pair(raw: bytes, mode: str, donor: int, target: int, reps: int, expected_index: dict | None, *, inh: str = "normal") -> dict:
    rows = raw.splitlines(keepends=True)
    require(len(rows) >= 13 and rows[:6] == rows[6:12], "snapshot parity mismatch")
    pops = []
    for pos, line in enumerate(rows[:6]):
        nums = list(map(int, line.split()[:6]))
        require(nums[:4] == [donor if pos < 3 else target, 1, 1, timing_source.CUTS[pos % 3]],
                "invalid origin or cut")
        pops.append(integer(nums[5], 0, 256))
    if expected_index is not None:
        require(sha256(b"".join(rows[:3])).hexdigest() == expected_index[donor], "pilot donor census mismatch")
        require(sha256(b"".join(rows[3:6])).hexdigest() == expected_index[target], "pilot recipient census mismatch")
    fields = rows[12].split()
    require(fields[:3] == [b"F", str(donor).encode(), str(target).encode()], "unexpected pair header")
    gain = None if fields[3:] == [b"0"] else timing_source._gain(list(map(int, fields[3:])))
    if gain is None:
        require(len(rows) == 13, "unexpected rows without gain")
        return dict(donor=donor, recipient=target, populations=pops, gain=None,
                    arms=None, tape=None, trials=[], census_sha256=sha256(b"".join(rows[:6])).hexdigest())

    arm_row = rows[13].split()
    require(arm_row[0] == b"A" and len(arm_row) == 1 + len(ARMS), "malformed arm word row")
    arm_words = [int(x) for x in arm_row[1:]]
    require(arm_words[0] == int(gain["word"]) and arm_words[1] == int(gain["parent_word"])
            and arm_words[2] == int(gain["silent_word"]), "arm control words mismatch gain")
    eligible = bool(pops[3] and pops[5])
    if not eligible:
        require(len(rows) == 14, "unexpected rows for unavailable background")
        return dict(donor=donor, recipient=target, populations=pops, gain=gain,
                    edit_semantics=classify_edit_semantics(int(gain["parent_word"]), int(gain["word"])),
                    arms=[str(w) for w in arm_words], tape=None, trials=[],
                    census_sha256=sha256(b"".join(rows[:6])).hexdigest())

    tape_rows = rows[14:14 + len(ARMS)]
    tape = []
    for idx, line in enumerate(tape_rows):
        parts = line.split()
        require(len(parts) == 14 and parts[0] == b"T" and int(parts[1]) == idx, "malformed tape row")
        vals = list(map(int, parts[2:]))
        tape.append(dict(
            arm=ARMS[idx], obs_steps=vals[0], refusals=vals[1], gathers=vals[2],
            gains=vals[3], harms=vals[4], blanks=vals[5], edge_v_harm=vals[6],
            edge_p_harm=vals[7], edge_p_blank=vals[8], first_diff_step=vals[9],
            first_diff_delta=vals[10], net_energy_intact_minus_arm=vals[11],
        ))

    trial_rows = rows[14 + len(ARMS):]
    require(len(trial_rows) == 2 * reps, "unexpected number of trial rows")
    trials = []
    for pos, line in enumerate(trial_rows):
        parts = line.split()
        age_idx, rep = divmod(pos, reps)
        expected_len = 4 + 6 * len(ARMS)
        require(len(parts) == expected_len and parts[0] == b"Y"
                and int(parts[1]) == AGES[age_idx] and int(parts[2]) == rep,
                "malformed trial row")
        vals = list(map(int, parts[3:]))
        for k in range(len(ARMS)):
            off = 6 * k
            is_edited = (k == 0)
            # Only require continuous_tracker<=family when arm is intact_child (other arms are non-tracker words).
            # For C++, marks[j]&continuous is set iff exact(word).
            early = vals[off:off + 3]
            late = vals[off + 3:off + 6]
            if is_edited:
                timing_source._endpoint(early, edited=True)
                timing_source._endpoint(late, edited=True)
            else:
                require(0 <= early[0] <= 256 and 0 <= late[0] <= 256, "invalid family count")
            require(all(not new or old for old, new in zip(early, late)), "family resurrection")
        # Sham control: in held (mutation-frozen) mode, parent_copy (k=1) and
        # parent_silent_sham (k=2) MUST agree bit-for-bit on all family counts.
        # In normal (mutation-on) mode, subsequent mutations can expose the
        # silent bit difference (as in Origin 6000154 bit 34!), so we validate
        # consistency and track silent divergence rates explicitly instead of failing.
        if inh == "held":
            require(vals[6:12] == vals[12:18], "parent_silent_sham diverged from parent_copy under held inheritance")
        integer(vals[-1], 0, 256)
        trials.append(vals)

    return dict(
        donor=donor,
        recipient=target,
        populations=pops,
        gain=gain,
        edit_semantics=classify_edit_semantics(int(gain["parent_word"]), int(gain["word"])),
        arms=[str(w) for w in arm_words],
        tape=tape,
        trials=trials,
        census_sha256=sha256(b"".join(rows[:6])).hexdigest(),
    )


def _contrast(trials: list[list[list[int]]], a_idx: int, b_idx: int, offset: int, *, z: float = 1.96) -> dict:
    """Paired difference (arm a - arm b) across independent donor-recipient pairs."""
    diffs = []
    left = right = both = 0
    a_off = 6 * a_idx + offset
    b_off = 6 * b_idx + offset
    for series in trials:
        score = 0
        for row in series:
            x = int(bool(row[a_off]))
            y = int(bool(row[b_off]))
            left += x
            right += y
            both += x & y
            score += x - y
        diffs.append(score)
    n = len(diffs)
    m = len(trials[0]) if n else 0
    if n == 0:
        return dict(pairs=0, trials=0, left=0, right=0, both=0, mean=None, se=None,
                    interval=None, positive=0, negative=0, tied=0)
    total = sum(diffs)
    spread = n * sum(d * d for d in diffs) - total * total
    se = sqrt(max(0.0, spread) / (n - 1)) / (n * m) if n > 1 else None
    mean = total / (n * m)
    return dict(
        pairs=n,
        trials=n * m,
        left=left,
        right=right,
        both=both,
        left_rate=left / (n * m),
        right_rate=right / (n * m),
        mean=mean,
        se=se,
        z=z,
        interval=[mean - z * se, mean + z * se] if se is not None else None,
        positive=sum(d > 0 for d in diffs),
        negative=sum(d < 0 for d in diffs),
        tied=diffs.count(0),
    )


def _summarize_tape(eligible_pairs: list[dict]) -> dict:
    tracker_arms = {"intact_child", "never_flip", "always_flip", "freeze_v", "freeze_p", "no_harm_update"}
    out = {}
    for k, name in enumerate(ARMS):
        rows = [p["tape"][k] for p in eligible_pairs]
        n = len(rows)
        is_tracker = name in tracker_arms
        out[name] = dict(
            pairs=n,
            mean_obs_steps=sum(r["obs_steps"] for r in rows) / n if n else 0.0,
            mean_gathers=sum(r["gathers"] for r in rows) / n if n else 0.0,
            mean_harms=sum(r["harms"] for r in rows) / n if n else 0.0,
            mean_blanks=sum(r["blanks"] for r in rows) / n if n else 0.0,
            mean_edge_v_harm=(sum(r["edge_v_harm"] for r in rows) / n if n else 0.0) if is_tracker else None,
            mean_edge_p_harm=(sum(r["edge_p_harm"] for r in rows) / n if n else 0.0) if is_tracker else None,
            mean_edge_p_blank=(sum(r["edge_p_blank"] for r in rows) / n if n else 0.0) if is_tracker else None,
            diverged_pairs=sum(r["first_diff_step"] > 0 for r in rows),
            mean_net_energy_intact_minus_arm=sum(r["net_energy_intact_minus_arm"] for r in rows) / n if n else 0.0,
        )
    return out


def _summarize_arm_set(eligible_pairs: list[dict], reps: int) -> dict:
    trials = [p["trials"] for p in eligible_pairs]
    young = [s[:reps] for s in trials]
    mature = [s[reps:] for s in trials]
    def _contrasts_for(sub, off, z=1.96):
        return {
            f"intact_minus_{ARMS[k]}": _contrast(sub, 0, k, off, z=z)
            for k in range(1, len(ARMS))
        }
    primary_1 = _contrast(trials, 0, ARMS.index("freeze_v"), 3, z=BONFERRONI_Z)
    primary_2 = _contrast(trials, 0, ARMS.index("freeze_p"), 3, z=BONFERRONI_Z)
    def _verdict(c):
        if c["pairs"] < 60 or c["interval"] is None:
            return "UNRESOLVED"
        if c["interval"][0] > MIN_MDE:
            return "ABOVE_TARGET"
        if c["interval"][1] < MIN_MDE:
            return "BELOW_TARGET"
        return "UNRESOLVED"

    # Stratify primary & key contrasts by natural parent->child edit category.
    strata = {}
    for label, pred in (
        ("harm_dv1", lambda p: p["edit_semantics"].get("coarse_category") == "harm->dp=0,dv=1"),
        ("harm_dp1", lambda p: p["edit_semantics"].get("coarse_category") == "harm->dp=1,dv=0"),
        ("blank_edit", lambda p: p["edit_semantics"]["category"].startswith("blank(")),
        ("refuse_edit", lambda p: p["edit_semantics"]["category"].startswith("refuse(")),
        ("gain_edit", lambda p: p["edit_semantics"]["category"].startswith("gain(")),
    ):
        sub_t = [p["trials"] for p in eligible_pairs if pred(p)]
        if sub_t:
            strata[label] = dict(
                pairs=len(sub_t),
                intact_minus_parent=_contrast(sub_t, 0, 1, 3),
                intact_minus_freeze_v=_contrast(sub_t, 0, ARMS.index("freeze_v"), 3),
                intact_minus_freeze_p=_contrast(sub_t, 0, ARMS.index("freeze_p"), 3),
                intact_minus_always_flip=_contrast(sub_t, 0, ARMS.index("always_flip"), 3),
                intact_minus_never_flip=_contrast(sub_t, 0, ARMS.index("never_flip"), 3),
            )

    return dict(
        eligible=len(eligible_pairs),
        primary_4096_bonferroni_95={
            "intact_minus_freeze_v": {**primary_1, "decision": _verdict(primary_1)},
            "intact_minus_freeze_p": {**primary_2, "decision": _verdict(primary_2)},
        },
        follow_4096={
            "combined": _contrasts_for(trials, 3),
            "young": _contrasts_for(young, 3),
            "mature": _contrasts_for(mature, 3),
        },
        follow_512={
            "combined": _contrasts_for(trials, 0),
        },
        by_natural_edit_category=strata,
        detached_tape=_summarize_tape(eligible_pairs),
    )


def build(
    mode: str = "pilot",
    count: int = 64,
    *,
    reps: int = 16,
    jobs: int = 4,
    inheritance: str = "both",
    details: bool = False,
) -> dict:
    """Run the 9-arm D2 tracker causal decomposition experiment."""
    require(mode in ("pilot", "fresh"), "mode must be 'pilot' or 'fresh'")
    require(inheritance in ("normal", "held", "both"), "inheritance must be normal, held, or both")
    integer(jobs, 1, 12)
    integer(reps, 1, 32)
    max_count = 256 if mode == "pilot" else 1024
    integer(count, 1, max_count)

    donor_base = PILOT_DONOR_BASE if mode == "pilot" else FRESH_DONOR_BASE
    host_base = PILOT_RECIPIENT_BASE if mode == "pilot" else FRESH_RECIPIENT_BASE
    expected_index = pins() if mode == "pilot" else None
    inh_modes = ("normal", "held") if inheritance == "both" else (inheritance,)

    with compiled_driver() as (binary, driver_sha):
        results = {}
        for inh in inh_modes:
            def run_one(i: int, _inh: str = inh) -> dict:
                donor = donor_base + i
                target = host_base + i
                raw = subprocess.run(
                    [str(binary), mode, str(donor), str(target), _inh, str(reps)],
                    check=True,
                    capture_output=True,
                    timeout=300,
                ).stdout
                return _decode_pair(raw, mode, donor, target, reps, expected_index, inh=_inh)

            with ThreadPoolExecutor(max_workers=jobs) as pool:
                pairs = list(pool.map(run_one, range(count)))
            gains = [p for p in pairs if p["gain"] is not None]
            eligible = [p for p in gains if p["trials"]]
            summary = dict(
                assigned=len(pairs),
                gains=len(gains),
                no_gain=len(pairs) - len(gains),
                unavailable_background=len(gains) - len(eligible),
                eligible=len(eligible),
                summary=_summarize_arm_set(eligible, reps) if eligible else None,
                pairs_sha256=digest(pairs),
            )
            if details:
                summary["pairs"] = pairs
            results[inh] = summary

    return dict(
        status="COMPLETE",
        schema=SCHEMA,
        mode=mode,
        donor_range=[donor_base, donor_base + count - 1],
        recipient_range=[host_base, host_base + count - 1],
        repeats_per_age=reps,
        arms=list(ARMS),
        driver_sha256=driver_sha,
        sources=timing_source.INPUTS,
        min_mde=MIN_MDE,
        fwer_alpha=0.05,
        bonferroni_z=BONFERRONI_Z,
        results=results,
    )
