"""Canonical little-endian W32 fields. No addresses, layout padding or CUDA scratch."""
from hashlib import sha256
import struct

# The W32 row has a fixed versioned columnar wire layout. The controller adds
# typed slot columns. Adapters may change physical layout, never this order.
FIELDS = (
    ("header", "Q", 24), ("occupancy", "H", 1024), ("resource", "H", 1024),
    ("scent", "H", 1024), ("waste", "H", 1024), ("impact", "H", 1024),
    ("pending", "H", 1024), ("wdl_due", "Q", 1024), ("wdl", "B", 1024),
    ("terrain", "B", 1024), ("jungle", "B", 1024), ("position", "H", 512),
    ("energy", "h", 512), ("health", "h", 512), ("age", "H", 512),
    ("birth_tick", "Q", 512), ("alive", "I", 16), ("uid", "Q", 512),
    ("parent_a", "Q", 512), ("parent_b", "Q", 512),
    ("policy", "b", 114688), ("traits", "h", 16384),
    ("expressed_policy", "i", 14336), ("expressed_traits", "h", 8192),
    ("config", "I", 23), ("genome", "B", 512*96), ("state", "I", 512),
    ("paid", "I", 512), ("mutations", "I", 512), ("decision", "i", 512*8),
)
LAYOUT = {}
SIZE = 0
for name, kind, count in FIELDS:
    width = struct.calcsize("<" + kind)
    LAYOUT[name] = (SIZE, width, kind, count)
    SIZE += width * count
ROW = LAYOUT["config"][0]
OVERLAY = SIZE - ROW + 1024  # unobserved, write-before-read spoilage scratch
MAGIC = b"DUET_D2_W32_V1\0"


def seal(state, source, model, tick):
    if len(state) != SIZE:
        raise ValueError("invalid W32 payload size")
    body = MAGIC + bytes.fromhex(source+model) + struct.pack("<Q", tick) + state
    return body + sha256(body).digest()


def restore(blob, source, model, tick, config):
    prefix = MAGIC + bytes.fromhex(source+model) + struct.pack("<Q", tick)
    if (len(blob) != len(prefix)+SIZE+32 or not blob.startswith(prefix)
            or sha256(blob[:-32]).digest() != blob[-32:]):
        raise ValueError("incompatible D2 checkpoint, model, source, cursor or digest")
    state = blob[len(prefix):-32]
    cursor, _, alive, status, completed = struct.unpack_from("<5Q", state, 8)
    if (len(config) != 92 or state[ROW:ROW+92] != config or cursor != completed
            or cursor > tick or (alive and cursor != tick) or status):
        raise ValueError("incompatible assignment or physical clock")
    return state


def compare(expected, actual, tick, assignment, operation):
    if expected == actual:
        return
    if len(expected) != SIZE or len(actual) != SIZE:
        raise ValueError("wrong canonical size")
    for field, (start, width, kind, count) in LAYOUT.items():
        end = start + width*count
        if expected[start:end] == actual[start:end]:
            continue
        index = next(i for i in range(start, end) if expected[i] != actual[i])
        element = (index-start)//width
        offset = start + width*element
        values = [struct.unpack_from("<"+kind, x, offset)[0] for x in (expected, actual)]
        slot = None
        if field == "alive":
            bits = values[0] ^ values[1]
            slot = element*32 + (bits & -bits).bit_length()-1
        elif field in ("genome", "decision"):
            slot = element // (96 if field == "genome" else 8)
        elif start >= LAYOUT["position"][0] and field != "config":
            slot = element % 512
        raise ValueError(f"{operation}: {assignment} tick={tick} slot={slot} "
                         f"{field}[{element}] expected={values[0]} observed={values[1]}")
