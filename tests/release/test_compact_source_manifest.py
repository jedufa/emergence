"""The generated public index must fit the normal file gate without exceptions."""
import json
from pathlib import Path

from tools.release import privacy_guard


def test_generated_index_is_compact_and_reviewable():
    path = Path(__file__).resolve().parents[2] / "SOURCE_MANIFEST.json"
    data = path.read_bytes()
    manifest = json.loads(data)
    assert manifest["schema_version"] == "emergence_public_source_manifest_v1"
    files = manifest["files"]
    assert files and all(set(row) == {"path", "bytes", "sha256", "attribution"} for row in files)
    assert [row["path"] for row in files] == sorted({row["path"] for row in files})
    assert data.endswith(b"\n")
    lines = [line.rstrip(b",") for line in data.splitlines() if line.startswith(b'{"path":')]
    assert [json.loads(line) for line in lines] == files
    assert not privacy_guard.content_findings(path.name, data)


def test_common_scope_preserves_individual_licensing_notices():
    path = Path(__file__).resolve().parents[2] / "SOURCE_MANIFEST.json"
    manifest = json.loads(path.read_bytes())
    common = manifest["attribution_key"]["first-party"]
    assert "eligible first-party scope" in common
    assert "LICENSE" in common and "THIRD_PARTY_NOTICES.md" in common
    records = {r["path"]: r["attribution"] for r in manifest["files"]}
    assert records["README.md"] == "first-party"
    assert "own terms" in records["LICENSE"]
    assert "LGPL-2.1-or-later" in records["engine/option_d/native/glibc_2_43_fma_math.cuh"]
    mixed = [v for k, v in records.items() if k.startswith("engine/tw_rngv2/")]
    assert mixed and all("Random123" in value and "fdlibm" in value for value in mixed)
