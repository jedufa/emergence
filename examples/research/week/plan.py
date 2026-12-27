"""Frozen, addressable W32 study. This file never launches experiments by itself."""
from itertools import product
import re

HEADER = tuple(("seed arm duration gap fee prefix ticks start_alive train_alive alive "
                "births breeders test_births test_breeders copies0 copies carriers "
                "decisions opportunities attempts spoiled skips reads mutations "
                "positive negative food_switches both prefix_hash fork_hash state_hash").split())
PANEL_HEADER = HEADER + tuple("late_" + key for key in HEADER)
BUNDLE = 16
ENVIRONMENTS = tuple(product((1, 2, 4, 8), (0, 400, 600, 700, 800, 850, 1400, 1600), (0, 16)))
TOTAL = BUNDLE * 4194304
PREFIX, TICKS = 2500, 6000
HASH = re.compile(r"[0-9a-f]{16}")


def batch(start, count):
    """Stop at a whole bundle. Each 64-bundle cycle covers the full design."""
    if start < 0 or count < 0 or start + count > TOTAL:
        raise ValueError("outside the reserved range")
    rows = []
    for case in range(start, start + count):
        block, arm = divmod(case, BUNDLE)
        cycle, offset = divmod(block, len(ENVIRONMENTS))
        env = ENVIRONMENTS[(offset * 37 + cycle * 13) % len(ENVIRONMENTS)]
        # 1,000,003 is odd, so this is injective modulo 2**27 over our range.
        seed = 600000000 + ((block * 1000003 + 87259) % (1 << 27))
        rows.append((seed, arm, *env, PREFIX, TICKS))
    return rows


def calibration(n):
    if not 0 <= n <= 8192:
        raise ValueError("invalid calibration count")
    return [(120000001 + i // 16, i % 16, (1, 4)[i // 16 % 2],
             (0, 1400)[i // 16 % 2], (0, 16)[i // 16 % 2], 67, 197)
            for i in range(n)]


def validate(cases, rows):
    """Check individual results and matched lanes, even in a permuted GPU batch."""
    if len(cases) != len(rows) or not cases:
        raise ValueError("empty or incomplete result")
    seen = {}

    def agree(key, value):
        if seen.setdefault(key, value) != value:
            raise ValueError(f"mismatched paired state {key}")

    for case, row in zip(cases, rows):
        if len(row) != len(HEADER) or any(not HASH.fullmatch(h) for h in row[-3:]):
            raise ValueError("invalid result layout or state fingerprint")
        if any(not v.isascii() or not v.isdecimal() for v in row[:-3]):
            raise ValueError("non-integer result")
        vals = tuple(map(int, row[:-3]))
        if vals[:7] != tuple(case):
            raise ValueError("case identity mismatch")
        (seed, arm, duration, gap, fee, prefix, ticks, start, train, alive, births,
         breeders, test_births, test_breeders, copies0, copies, carriers, decisions,
         opportunities, attempts, bad, skips, reads, mutations, positive, negative,
         food, both) = vals
        if not (max(start, train, alive) <= 512 and breeders <= births
                and test_breeders <= min(breeders, test_births) and test_births <= births
                and born_bound(start, train, alive, births, test_births)
                and start <= decisions <= ticks * 512 and births <= decisions // 2
                and bad <= attempts and attempts + skips <= opportunities <= decisions
                and reads <= opportunities and mutations <= 8 * (births - test_births)
                and positive + negative <= alive and food <= alive
                and max(0, positive + food - alive) <= both <= min(positive, food)
                and carriers <= alive and carriers <= copies <= 2 * carriers):
            raise ValueError(f"inconsistent population, action or probe counts {case}")
        if (not start and (births or decisions or train or alive)) or (
                not train and (test_births or alive)):
            raise ValueError("extinction cannot be reversed")
        if 5 <= arm <= 7:
            if copies0 != (start + 15) // 16:
                raise ValueError("unexpected marker seeding")
        elif copies0 or copies or carriers:
            raise ValueError("unexpected rare marker")
        if ((arm in (0, 5) and (attempts or skips != opportunities)) or
                (arm in (2, 6) and bad) or (arm == 1 and skips)
                or (arm < 8 and mutations) or ((arm < 8 or arm == 13) and (positive or negative))):
            raise ValueError(f"control violation {case}")
        key = (seed, duration, gap, fee, prefix, ticks)
        agree((key, "prefix"), (start, row[-3]))
        if 8 <= arm <= 11 or arm in (14, 15):
            agree((key, "fork", arm >= 14), (train, row[-2], mutations,
                                             births - test_births))
        if arm in (0, 5):
            agree((key, "neutral"), vals[7:14] + vals[17:28])
        agree((key, "duplicate", arm), tuple(row))


def born_bound(start, train, alive, births, test_births):
    return train <= start + births - test_births and alive <= train + test_births


def extension(ticks):
    """Continue the same world to four times the original test exposure."""
    return 3 * (ticks - ticks * 3 // 4)


def validate_panel(cases, rows):
    """Check both snapshots, including histories and counts across the extra ticks."""
    n = len(HEADER)
    if len(cases) != len(rows) or any(len(row) != 2 * n for row in rows):
        raise ValueError("incomplete dual-horizon output")
    early, late = [r[:n] for r in rows], [r[n:] for r in rows]
    validate(cases, early)
    extended_cases, extended_rows = [], []
    for c, a, b in zip(cases, early, late):
        # The stored horizon determines the actual transfer time, so it must
        # stay fixed. Only the bound on total active decisions is extended.
        if (a[:9] != b[:9] or a[-3:-1] != b[-3:-1] or a[14] != b[14] or a[23] != b[23]
                or int(a[10]) - int(a[12]) != int(b[10]) - int(b[12])
                or any(int(a[j]) > int(b[j]) for j in (10, 11, 12, 13, 17, 18, 19, 20, 21, 22))):
            raise ValueError("inconsistent history across horizons")
        if a[9] == "0" and (b[9] != "0" or a[10:28] != b[10:28]):
            raise ValueError("activity after extinction")
        extra = extension(c[6])
        births = int(b[10]) - int(a[10])
        decisions = int(b[17]) - int(a[17])
        if not (int(a[9]) <= decisions <= extra * 512 and births <= decisions // 2
                and int(b[9]) <= int(a[9]) + births):
            raise ValueError("inconsistent continuation population")
        elapsed = c[6] + extra
        extended_cases.append((*c[:6], elapsed))
        extended_rows.append([*b[:6], str(elapsed), *b[7:]])
    validate(extended_cases, extended_rows)
