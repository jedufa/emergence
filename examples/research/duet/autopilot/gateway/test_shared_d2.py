"""The existing ERG surface previews shared requests without allocating work."""
import json
from pathlib import Path

import pytest

from examples.research.duet.shared import science
from examples.research.duet.shared.capabilities import capabilities
from . import panel, shared_d2, wire
from .test_gateway import REVISION, http
from .test_pipeline import edit, entry, lab
from .test_pipeline_native import native_queue, pytestmark as native_required

SAMPLE = json.loads(Path(science.__file__).with_name("request.json").read_text())


def proposal(backend="cpu", **params):
    return dict(template=f"duet.d2.{backend}.v1", source_revision=REVISION,
                engine_sha256=science.source_sha256(),
                question="Does feedback affect survival?",
                hypothesis="Active changes outcomes.", alternative="The timing alone matters.",
                prediction="More active survivors.", falsifier="Fewer or equal survivors.",
                parameters=dict(SAMPLE, backend=backend, **params))


def preflight(client, design):
    return client.call("preflight_experiment", body=dict(
        request_id="preview-shared-" + design["template"], proposal=design))


def test_disabled_discovery_matches_science_and_preview_is_read_only(lab):
    service, client, _ = lab
    code, response = client.call("list_capabilities")
    assert code == 200
    routes = {route["template"]: route for route in response["templates"]}
    assert {panel.FIXTURE, panel.REAL, *shared_d2.TEMPLATES} <= routes.keys()
    matrix = capabilities()
    schema = wire.SPEC["components"]["schemas"]["D2Parameters"]["properties"]
    assert schema["schema_version"]["const"] == matrix["mechanism"]
    assert [schema["world_size"]["const"]] == matrix["world_sizes"]
    assert schema["states"]["enum"] == matrix["states"]
    assert schema["arms"]["items"]["enum"] == matrix["arms"]
    results = {}
    for template, backend in shared_d2.TEMPLATES.items():
        route = routes[template]
        assert route["parameter_schema_id"] == "D2Parameters"
        assert not route["enabled"] and route["rehearsal_state"] == "required"
        assert route["execution_kind"] == ("gpu" if backend == "cuda" else "cpu")
        assert route["control_actions"] == [] and route["resume_unit"] == "none"
        design = proposal(backend)
        assert route["engine_sha256"] == design["engine_sha256"]
        assert route["source_revision"] == design["source_revision"]
        request = science.validate(design["parameters"])
        code, error = preflight(client, design)
        assert code == 422 and error["code"] == "capability_unavailable"
        assert preflight(client, design) == (code, error)
        count = len(request["origins"]) * len(request["arms"])
        assert error["preview"] == dict(
            backend=backend, source_revision=REVISION, admitted=False,
            local_qualified=matrix["routes"][backend]["qualified"],
            engine_sha256=route["engine_sha256"], assigned_rows=count,
            logical_world_ticks=count * request["total_ticks"],
            semantic_sha256=science.semantic_sha256(request),
            execution_sha256=science.execution_sha256(request))
        results[backend] = error["preview"]
    assert results["cpu"]["semantic_sha256"] == results["cuda"]["semantic_sha256"]
    assert results["cpu"]["execution_sha256"] != results["cuda"]["execution_sha256"]
    for table in ("commands", "plans", "jobs", "pipeline_items"):
        assert not service.db.execute(f"SELECT 1 FROM {table}").fetchone()


@pytest.mark.parametrize("changes", [
    {"checkpoint_ticks": [5, 3]}, {"checkpoint_ticks": [SAMPLE["total_ticks"]]},
    {"workers": 2}, {"trace": True, "total_ticks": 2048},
])
def test_local_semantics_checked_before_route_denial(changes):
    design = proposal("cuda", **changes)
    with pytest.raises(wire.Error) as failure:
        shared_d2.Discovery(REVISION).guard(design)
    assert failure.value.code == "unsupported_d2_design"


def test_reject_stale_or_wrong_route(lab):
    _, client, _ = lab
    for changes, code in [
        ({"template": "duet.d2.cuda.v1"}, "backend_mismatch"),
        ({"source_revision": "f" * 40}, "source_changed"),
        ({"engine_sha256": panel.ENGINE}, "source_changed"),
    ]:
        status, response = preflight(client, dict(proposal(), **changes))
        assert status in (409, 422) and response["code"] == code
        assert "preview" not in response


@pytest.mark.parametrize("changes", [
    {"states": 3}, {"world_size": 64}, {"schema_version": "v0"}, {"code": "script"},
    {"checkpoint_path": "relative"}, {"origins": [12, 12]}, {"trace": 1}, {"gap_ticks": [0]},
    {"checkpoint_ticks": list(range(1, 34))},
])
def test_wire_rejects_unsupported_inputs(changes):
    with pytest.raises(wire.Error, match="Contract validation"):
        wire.validate({"$ref": "#/components/schemas/PreflightRequest"},
                      dict(request_id="invalid-request-0001", proposal=proposal(**changes)))


@native_required
def test_native_authorization_cannot_dispatch_or_enqueue_a_partial_edit(native_queue):
    workstation, request, _, _ = native_queue
    request["entries"].append(dict(request["entries"][0], proposal=proposal("cuda")))
    with workstation() as service, http(service) as (client, _):
        assert client.call("list_capabilities")[1]["templates"][0]["enabled"]
        code, error = client.call("edit_pipeline", body=request)
        assert code == 422 and error["code"] == "capability_unavailable"
        assert error["preview"]["admitted"] is False
        state = client.call("get_pipeline")[1]
        assert (state["revision"], state["waiting"]) == (0, 0)
        assert not service.db.execute("SELECT 1 FROM pipeline_items").fetchone()


def test_rejected_replace_preserves_other_client_and_waiting_item(lab):
    service, client, other = lab
    receipt = client.call("edit_pipeline", body=edit(0, entries=[entry()]))[1]
    item, = receipt["item_ids"]
    rejected = edit(1, "replace", item_id=item, entries=[dict(entry(), proposal=proposal())])
    assert client.call("edit_pipeline", body=rejected)[0] == 422
    assert other.call("get_pipeline_item", resource_id=item)[0] == 404
    assert client.call("get_pipeline_item", resource_id=item)[1]["state"] == "waiting"
    assert client.call("get_pipeline")[1]["revision"] == 1
    service.tick()
    assert client.call("get_pipeline")[1]["active_job_id"]


def test_incomplete_install_preserves_original_templates(monkeypatch):
    design = proposal()

    def missing():
        raise FileNotFoundError("sensitive source file")

    monkeypatch.setattr(science, "source_sha256", missing)
    discovery = shared_d2.Discovery(REVISION)
    assert list(discovery.templates()) == []
    with pytest.raises(wire.Error) as error:
        discovery.guard(design)
    assert error.value.code == "capability_unavailable" and "sensitive" not in str(error.value)
    discovery.guard(entry()["proposal"])


def test_reconnect_after_lost_poll_does_not_replace_active_work(lab, monkeypatch, tmp_path):
    """Use a fixture job to exercise the protocol while both D2 routes are blocked."""
    from .client import Client
    from .test_gateway import accept

    service, client, other = lab
    accepted, original = accept(service, client)
    job = accepted["job_id"]
    service.tick()
    service.tick()
    before = client.call("get_job", resource_id=job)[1]
    assert before["progress"]["committed_rows"] == 3
    assert preflight(client, proposal("cuda"))[0] == 422
    with monkeypatch.context() as patch:
        def unavailable(*args):
            wire.fail(503, "host_unavailable", "Lost poll.", retry=15)

        patch.setattr(service, "request", unavailable)
        status, error = client.call("get_job", resource_id=job)
        assert status == 503 and error["retryable"]
    recovered = Client(client.base, client.bearer)
    assert recovered.call("submit_experiment", body=original) == (202, accepted)
    assert recovered.call("get_job", resource_id=job) == (200, before)
    cancel = dict(action="cancel", reason="Isolation test",
                  expected_revision=before["revision"], request_id="other-cancel-d2-0001")
    assert other.call("control_job", resource_id=job, body=cancel)[0] == 404
    for _ in range(3):
        service.tick()
    summary = recovered.call("get_summary", resource_id=job)[1]
    assert summary["audit_state"] == "verified_complete" and summary["committed_rows"] == 8
    output = tmp_path / "verified.json"
    meta = recovered.download(summary["artifact_ids"][0], output)
    data = output.read_bytes()
    assert len(data) == meta["size_bytes"] and wire.sha(data) == meta["sha256"]
    assert json.loads(data) == summary


def test_public_cuda_requires_device_admission_before_allocation(monkeypatch, tmp_path):
    from importlib.util import find_spec
    from eiel_composition import science_request_v1_front_door as front
    from examples.research.duet.shared import provider

    if find_spec(f"{__package__}.gpu_access") is not None:
        pytest.skip("This check applies to a source checkout without the installed adapter.")
    monkeypatch.setattr(front, "DEFAULT_SCIENCE_RUNTIME_ROOT", tmp_path)
    monkeypatch.setattr(provider, "_lease_and_execute", lambda *_: pytest.fail("unexpected launch"))
    with pytest.raises(ValueError, match="installed ERG device adapter"):
        science.run(dict(SAMPLE, backend="cuda"))
    assert not list(tmp_path.iterdir())


def test_client_grant_routes_do_not_create_fixture_commands(lab):
    service, client, _ = lab
    body = dict(request_id="grant-request-0001", purpose="Discover whether D2 is available.",
                expires_at="2031-01-01T00:00:00Z", templates=["duet.d2.cpu.v1"],
                budgets=dict(max_gpu_seconds=300, max_elapsed_seconds=300, max_artifact_bytes=1024**3),
                limits=dict(max_attempts_per_job=1, max_attempts=1, max_queued_jobs=1,
                            autonomous_followup=False, summary_export=True))
    status, error = client.call("request_grant", body=body)
    assert status == 422 and error["code"] == "capability_unavailable"
    status, error = client.call("get_grant_request", resource_id=body["request_id"])
    assert status == 404 and error["code"] == "capability_unavailable"
    assert not service.db.execute("SELECT 1 FROM commands").fetchone()
