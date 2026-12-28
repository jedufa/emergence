"""Reviewable scientific memory. Compare records, not transcripts or commit counts."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import stat

from . import ROOT, encode
from .navigate import Catalog, clip, digest, words

SCHEMA = "emergence.memory.v1"
REGISTRY = "tools/assist/knowledge.json"
KINDS = {"finding", "hypothesis", "failure", "contradiction", "decision", "limitation", "next"}
CONFIDENCE = {"supported", "observed", "case", "inconclusive", "open", "planned", "blocked", "policy"}
KEEP = {"failure", "contradiction", "limitation", "next"}


def _unique(items):
    mapping = dict(items)
    if len(mapping) != len(items):
        raise ValueError("duplicate scientific memory field")
    return mapping


def _records(data):
    """Validate the same schema for the public review and private checkpoints."""
    if (not isinstance(data, dict) or set(data) != {"schema", "records"}
            or data["schema"] != SCHEMA or not isinstance(data["records"], list)):
        raise ValueError("invalid scientific memory schema")
    records, hashes, tracks = {}, {}, set()
    for row in data["records"]:
        if not isinstance(row, dict) or set(row) != {"id", "track", "kind", "confidence", "text", "evidence"}:
            raise ValueError("invalid scientific memory fields")
        key = row["id"]
        if (not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9-]{0,63}", key)
                or key in records or row["track"] not in ("cpu", "gpu", "both")
                or row["kind"] not in KINDS or row["confidence"] not in CONFIDENCE
                or not isinstance(row["text"], str) or not row["text"].strip()
                or not isinstance(row["evidence"], list) or not row["evidence"]):
            raise ValueError(f"invalid or duplicate memory record {key}")
        if row["kind"] == "next":
            tracks.add(row["track"])
        for ref in row["evidence"]:
            if (not isinstance(ref, dict) or set(ref) != {"at", "sha256"}
                    or not isinstance(ref["at"], str) or not isinstance(ref["sha256"], str)
                    or not re.fullmatch(r"[a-f0-9]{64}", ref["sha256"])):
                raise ValueError(f"invalid evidence for {key}")
            name, _, line = ref["at"].rpartition(":")
            if (not re.fullmatch(r"[1-9][0-9]{0,8}", line) or not name.endswith((".md", ".csv"))
                    or Path(name).is_absolute() or ".." in Path(name).parts
                    or hashes.setdefault(name, ref["sha256"]) != ref["sha256"]):
                raise ValueError(f"invalid or conflicting source for {key}")
        records[key] = row
    if not {"cpu", "gpu"} <= tracks:
        raise ValueError("record the next step for both CPU and GPU")
    return dict(sorted(records.items())), hashes


def _verify(cat, records, hashes):
    """Check all citations before filtering so a narrow query cannot hide drift."""
    tracked, lines, errors = set(cat.names), {}, {}
    for name, expected in hashes.items():
        data = cat.data(name) if name in tracked else b""
        observed = digest(data) if data else None
        if observed != expected:
            errors[name] = dict(expected=expected, observed=observed, records=[])
        else:
            lines[name] = data.decode("utf8").splitlines()
    for row in records.values():
        for ref in row["evidence"]:
            name, _, raw = ref["at"].rpartition(":")
            if name in errors:
                affected = errors[name]["records"]
                if row["id"] not in affected:
                    affected.append(row["id"])
            elif int(raw) > len(lines[name]) or not lines[name][int(raw)-1].strip():
                raise ValueError(f"missing evidence line {ref['at']}")
    return lines, errors


def _show(row, lines):
    evidence = []
    for ref in row["evidence"]:
        if lines is None:
            evidence.append(ref["at"])
        else:
            name, _, number = ref["at"].rpartition(":")
            line = int(number)-1
            evidence.append(dict(ref, excerpt=clip(" ".join(lines[name][line:line+3]), 420)))
    return dict(row, evidence=evidence)


def _outside(path):
    if path.is_symlink() or path.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("use a private checkpoint file outside the checkout")


def _restore(path):
    _outside(path)
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("checkpoint must be a private regular file owned by you")
    saved = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    if (not isinstance(saved, dict) or set(saved) != {"snapshot", "sha256"}
            or digest(encode(saved["snapshot"]).encode()) != saved["sha256"]):
        raise ValueError("invalid scientific memory checkpoint")
    return _records(saved["snapshot"])


def memory(args):
    """A checkpoint acknowledges the complete review, never a filtered excerpt."""
    if (args.topic is not None or args.lookup is not None) and (args.save or args.restore):
        raise ValueError("use a complete briefing for checkpoints")
    cat = Catalog(ROOT)
    raw = cat.data(REGISTRY)
    if not raw:
        raise ValueError(f"missing scientific review {REGISTRY}")
    data = json.loads(raw, object_pairs_hook=_unique)
    records, hashes = _records(data)
    lines, errors = _verify(cat, records, hashes)
    if errors:
        return dict(ok=False, source_drift=errors,
                    next="Review changed or missing evidence before using or saving this briefing.")
    snapshot = dict(schema=SCHEMA, records=list(records.values()))
    revision = digest(encode(snapshot).encode())
    result = dict(schema=SCHEMA, revision=revision)
    if args.restore:
        old, before = _restore(args.restore)
        added = sorted(records.keys() - old.keys())
        updated = sorted(k for k in records.keys() & old.keys() if records[k] != old[k])
        removed = sorted(old.keys() - records.keys())
        result["changed"] = bool(added or updated or removed)
        if result["changed"]:
            # A corrected source digest alone should not repeat every claim in the file.
            revised = [k for k in updated if _show(old[k], None) != _show(records[k], None)]
            result["added"] = added
            result["updated"] = updated
            result["source_only"] = sorted(set(updated) - set(revised))
            shown = added + (updated if args.full else revised)
            result["records"] = [_show(records[k], lines if args.full else None) for k in shown]
            # A removed or reclassified negative result must remain visible.
            result["removed"] = [_show(old[k], None) for k in removed]
            result["prior_alerts"] = [_show(old[k], None) for k in revised if old[k]["kind"] in KEEP]
            result["source_changes"] = {p: [before.get(p), hashes.get(p)] for p in sorted(before.keys() | hashes.keys())
                                        if before.get(p) != hashes.get(p)}
    else:
        selected = set(records)
        if args.lookup is not None:
            if args.lookup not in records:
                raise ValueError("unknown scientific memory id")
            selected = {args.lookup}
        elif args.topic is not None:
            terms = set(words(args.topic))
            if not terms:
                raise ValueError("provide a topic")
            selected = {key for key, row in records.items()
                        if terms.issubset(words(" ".join([key, row["track"], row["kind"], row["text"]])))}
        if args.topic is not None or args.lookup is not None:
            result["matches"] = sorted(selected)
            selected.update(k for k, row in records.items() if row["kind"] in KEEP)
        result["records"] = [_show(row, lines if args.full else None)
                             for key, row in records.items() if key in selected]
        result["scope"] = ("Curated public records only. Source bytes checked. Review the underlying evidence. "
                           "Filters retain failures, contradictions, limitations and both tracks' next steps.")
    if args.save:
        _outside(args.save)
        body = encode(dict(snapshot=snapshot, sha256=revision))
        with os.fdopen(os.open(args.save, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as stream:
            stream.write(body+"\n")
        result["saved"] = True
    return result


def register(subparsers):
    p = subparsers.add_parser("memory", help="read verified scientific notes or changes since a private checkpoint")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--topic", help="match all terms and retain critical counterevidence")
    group.add_argument("--lookup", metavar="ID", help="read one record with standing caveats")
    p.add_argument("--save", type=Path, help="write a new owner-only checkpoint outside the checkout")
    p.add_argument("--restore", type=Path, help="show only changes since a complete checkpoint")
    p.set_defaults(handler=memory)
