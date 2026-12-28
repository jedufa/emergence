"""Strict, provider-independent JSON and compilation of bounded study graphs."""

import hashlib
import json
import re


CONTRACT = {
    "reply": "Return one JSON object. Use only the envelope and fields for one action.",
    "envelope": {
        "version": 1, "request_id": "echo", "attempt_id": "echo", "snapshot_sha256": "echo",
        "action": "choose one", "evidence": ["cite one or more distinct keys from evidence"],
    },
    "actions": {
        "abstain": {"reason": "text", "description": "what remains unknown"},
        "request_capability": {"reason": "text", "description": "missing functionality"},
        "request_evidence": {"reason": "text", "handles": ["one to three distinct evidence keys"]},
        "propose": {
            "hypothesis": "text", "alternative": "text", "analysis": "matched_removal.v1",
            "prediction": "Removal loses survival on both eligible fields.",
            "falsifier": "An informative matched field retains survival after removal.",
            "experiments": [
                {"id": "a", "template": "mechanism.v1", "source": "use survey handle", "fields": "unused"},
                {"id": "b", "template": "survey.v1", "founders": 1, "range": "unused"},
                {"id": "c", "template": "mechanism.v1", "source": "b", "fields": "unused"},
            ],
        },
    },
    "limits": [
        "Copy the exact prediction and falsifier for this fixed evaluator.",
        "Propose only for a supplied target. Cite target_handle when present.",
        "Use 1-8 nodes, unique IDs matching [A-Za-z][A-Za-z0-9_-]{0,31}.",
        "Use positive integer founders within budget. Every new survey needs a mechanism.",
        "A mechanism source is the exact supplied survey handle or a new survey ID.",
        "Keep text fields nonempty and at most 2048 characters each.",
    ],
}


class StaleReply(ValueError):
    """Reply belongs to another request, evidence snapshot or lease generation."""


def _check(condition, detail):
    if not condition:
        raise ValueError(detail)


def _tree(value, depth=0):
    _check(depth < 16 or not isinstance(value, (dict, list, tuple)), "excessive JSON depth")
    if isinstance(value, dict):
        for key, child in value.items():
            _check(isinstance(key, str), "non-string object key")
            _tree(child, depth + 1)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _tree(child, depth + 1)


def dumps(obj):
    _tree(obj)
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    text.encode("utf-8")  # Reject unpaired surrogate escapes even in object keys.
    return text


def digest(obj):
    return hashlib.sha256(dumps(obj).encode("utf-8")).hexdigest()


def _unique(pairs):
    result = dict(pairs)
    _check(len(result) == len(pairs), "duplicate JSON key")
    return result


def loads(raw: bytes):
    _check(isinstance(raw, bytes) and len(raw) <= 65536, "expected up to 64 KiB of JSON")
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    except RecursionError as exc:
        raise ValueError("excessive JSON depth") from exc
    dumps(value)  # Check depth, Unicode and finite numbers, including overflow.
    return value


def _handles(values, evidence, limit):
    _check(isinstance(values, list) and 1 <= len(values) <= limit, "bad evidence count")
    _check(all(isinstance(h, str) and h in evidence for h in values), "unknown evidence")
    _check(len(values) == len(set(values)), "repeated evidence")


def _graph(nodes, survey):
    """Two template types suffice to make acyclicity a structural property."""
    _check(isinstance(nodes, list) and 1 <= len(nodes) <= 8, "bad experiment count")
    _check(isinstance(survey, str) and survey, "missing audited survey handle")
    ids, surveys, sources = {survey}, set(), set()
    for node in nodes:
        _check(isinstance(node, dict), "bad node")
        key = node.get("id")
        _check(isinstance(key, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,31}", key)
               and key not in ids, "invalid or duplicate node id")
        ids.add(key)
        if node.get("template") == "survey.v1":
            _check(node.keys() == {"id", "template", "range", "founders"}
                   and node["range"] == "unused", "bad survey template")
            _check(type(node["founders"]) is int and 1 <= node["founders"] <= 10000,
                   "bad founder count")
            surveys.add(key)
        else:
            _check(node.keys() == {"id", "template", "fields", "source"}
                   and node["template"] == "mechanism.v1" and node["fields"] == "unused"
                   and isinstance(node["source"], str), "bad mechanism template")
            sources.add(node["source"])
    _check(sources and surveys <= sources <= surveys | {survey}, "unresolved graph or unused survey")


def validate(raw: bytes, request: dict) -> dict:
    reply = loads(raw)
    _check(isinstance(reply, dict), "expected a reply object")
    action = reply.get("action")
    _check(isinstance(action, str) and action in CONTRACT["actions"], "unknown action")
    fields = CONTRACT["actions"][action].keys()
    _check(reply.keys() == CONTRACT["envelope"].keys() | fields, "missing or unknown field")
    _check(type(reply["version"]) is int and reply["version"] == 1, "unsupported reply version")
    for key in ("request_id", "attempt_id", "snapshot_sha256"):
        if not isinstance(reply[key], str) or not reply[key] or reply[key] != request[key]:
            raise StaleReply("stale " + key)
    _check(re.fullmatch(r"[0-9a-f]{64}", reply["snapshot_sha256"]), "invalid snapshot digest")
    evidence = request["evidence"]
    _handles(reply["evidence"], evidence, len(evidence))
    for key in fields - {"handles", "experiments"}:
        value = reply[key]
        _check(isinstance(value, str) and value.strip() and len(value) <= 2048, "invalid " + key)
    if action == "request_evidence":
        _handles(reply["handles"], evidence, 3)
    elif action == "propose":
        _check(reply["analysis"] == "matched_removal.v1", "unsupported analysis")
        for key in ("prediction", "falsifier"):
            _check(reply[key] == CONTRACT["actions"]["propose"][key], "unsupported prediction direction")
        target = request.get("target")
        _check(isinstance(target, list) and len(target) == 7
               and all(type(v) is int and abs(v) < 128 for v in target)
               and target[0] in (0, 1), "missing or invalid target")
        if request.get("target_handle") is not None:
            _check(request["target_handle"] in reply["evidence"], "missing target citation")
        _graph(reply["experiments"], request["survey"])
    return reply


def compile_plan(response: dict, request: dict, first: int, index: int, max_founders: int) -> list:
    """Pure preview. The caller must commit both cursors and all nodes atomically."""
    proposal = validate(dumps(response).encode("utf-8"), request)
    _check(proposal["action"] == "propose", "expected proposal")
    _check(all(type(x) is int and x >= 0 for x in (first, index, max_founders)), "invalid allocation")
    plan = []
    for node in sorted(proposal["experiments"], key=lambda n: n["template"] != "survey.v1"):
        compiled = {"id": node["id"], "template": node["template"]}
        if node["template"] == "survey.v1":
            n = node["founders"]
            _check(first + n <= 100000 and n <= max_founders, "founder allocation exhausted")
            compiled.update(first=first, n=n)
            first += n
            max_founders -= n
        else:
            _check(index < 1000, "field allocation exhausted")
            compiled.update(source=node["source"], index=index)
            index += 1
        plan.append(compiled)
    return plan
