"""Exercise the actual local HTTP/CLI contract without simulations or a live relay."""
import copy
from contextlib import contextmanager
import json
from threading import Thread
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import pytest

from . import panel, wire
from .client import Client
from .coordinator import Coordinator
from .policy import Policy
from .transport import ASSERTION, assertion, host_dispatch, serve_on

NOW = 1_800_000_000
REVISION = "a" * 40


def owner_policy(path):
    data = {"fixtures_enabled": True, "admission_enabled": True, "emergency_stop": False,
            "principals": {name: {"scopes": ["read", "submit", "control", "analysis", "export"],
                                  "token_sha256": wire.sha(name.encode()), "expires_at": panel.utc(NOW + 1000)}
                           for name in ("researcher", "other")},
            "grants": {"owner-grant": {"principal": "researcher", "expires_at": panel.utc(NOW + 500),
                                      "max_jobs": 4,
                                      "budgets": dict(max_logical_world_ticks=1_000_000, max_gpu_seconds=100,
                                                      max_cpu_seconds=10, max_elapsed_seconds=1000,
                                                      max_artifact_bytes=1_000_000)}}}
    path.touch(mode=0o600)
    path.write_bytes(wire.encode(data))
    return data


@contextmanager
def http(coordinator, relay_key=None):
    with serve_on(("127.0.0.1", 0), host_dispatch(coordinator, relay_key)) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        origin = f"http://127.0.0.1:{server.server_port}"
        try:
            yield Client(origin, "researcher"), Client(origin, "other")
        finally:
            server.shutdown()
            thread.join()


def proposal():
    return dict(template=panel.FIXTURE, engine_sha256=panel.ENGINE, question="What survives?",
                hypothesis="Treatment outlasts control", alternative="Control persists",
                prediction="Positive paired difference", falsifier="Zero or negative difference",
                design_role="exploratory", analysis_id=panel.SURVIVAL, parent_job_id=None,
                parent_snapshot_id=None, question_id=None,
                parameters=dict(founders=4, fields_per_founder=1, control_arm="blank",
                                prefix_ticks=20, challenge_ticks=10, max_batch_width=3,
                                arms=[dict(arm_id="blank", mode=0, law=0, intervention=0),
                                      dict(arm_id="copy", mode=1, law=0, intervention=0)]),
                budget=dict(max_logical_world_ticks=1000, max_gpu_seconds=10,
                            max_elapsed_seconds=120, max_artifact_bytes=30_000))


def accept(coordinator, client):
    status, receipt = client.call("preflight_experiment", body=dict(request_id="preflight-request-01",
                                                                   proposal=proposal()))
    assert status == 202
    coordinator.tick()
    status, command = client.call("get_command", resource_id=receipt["command_id"])
    assert status == 200 and command["current_state"] == "applied"
    status, plan = client.call("get_plan", resource_id=command["plan_id"])
    assert status == 200 and plan["estimate"]["assigned_rows"] == 8
    request = dict(request_id="submission-request-01", plan_id=plan["id"],
                   plan_sha256=plan["plan_sha256"], grant_id="owner-grant")
    status, accepted = client.call("submit_experiment", body=request)
    assert status == 202
    return accepted, request


def test_reconnection_completion_export_analysis(tmp_path):
    policy_path = tmp_path / "policy.json"
    owner_policy(policy_path)
    root = tmp_path / "store"
    def instantiate():
        return Coordinator(root, Policy(policy_path), clock=lambda: NOW, revision=REVISION)

    with instantiate() as service, http(service) as (client, other):
        assert client.call("list_capabilities")[1]["templates"][0]["enabled"] is False
        service.tick()
        assert client.call("research_status")[1]["host_state"] == "online"
        accepted, submit = accept(service, client)
        job_id = accepted["job_id"]
        assert other.call("get_job", resource_id=job_id)[0] == 404
        assert client.call("submit_experiment", body=submit) == (202, accepted)
        assert client.call("submit_experiment", body=dict(submit, request_id="submission-another-01"))[0] == 409
        assert client.call("submit_experiment", body=dict(submit, plan_sha256="b" * 64))[0] == 409
        service.tick()
        running = client.call("get_job", resource_id=job_id)[1]
        service.tick()
        state = client.call("get_job", resource_id=job_id)[1]
        assert state["progress"]["committed_rows"] == 3
        assert state["revision"] == running["revision"]
        assert client.call("control_job", resource_id=job_id, body=dict(
            request_id="pause-stale-request", action="pause", reason="fixture",
            expected_revision=0))[0] == 409
        assert client.call("control_job", resource_id=job_id, body=dict(
            request_id="pause-valid-request", action="pause", reason="fixture",
            expected_revision=state["revision"]))[0] == 202
        assert client.call("get_summary", resource_id=job_id)[1]["audit_state"] == "verified_partial"
        events = client.call("poll_events", query={"limit": 1})[1]
        assert events["page"]["has_more"]
        cursor = events["page"]["next_cursor"]

    with instantiate() as service, http(service) as (client, other):
        assert client.call("submit_experiment", body=submit) == (202, accepted)
        assert other.call("poll_events", query={"cursor": cursor})[0] == 410
        page = client.call("poll_events", query={"cursor": cursor})[1]
        assert page["page"]["watermark"] == events["page"]["watermark"]
        state = client.call("get_job", resource_id=job_id)[1]
        assert client.call("control_job", resource_id=job_id, body=dict(
            request_id="resume-valid-request", action="resume", reason="fixture",
            expected_revision=state["revision"]))[0] == 202
        for _ in range(3):
            service.tick()
        state = client.call("get_job", resource_id=job_id)[1]
        assert state["state"] == "completed" and state["generation"] == 2
        status, summary = client.call("get_summary", resource_id=job_id)
        assert status == 200 and summary["committed_rows"] == 8
        assert client.call("list_jobs")[1]["items"] == [state]
        assert "Synthetic fixture" in summary["limitations"][0]
        artifact_id, = summary["artifact_ids"]
        meta = client.call("list_artifacts", resource_id=job_id,
                           query={"snapshot_id": summary["snapshot_id"]})[1]["items"][0]
        output = tmp_path / "result.json"
        assert client.download(artifact_id, output) == meta
        assert json.loads(output.read_bytes()) == summary
        assert other.call("read_artifact_chunk", resource_id=artifact_id, query={"offset": 0, "length": 1})[0] == 404
        status, receipt = client.call("run_analysis", body=dict(
            request_id="analysis-request-001", grant_id="owner-grant", analysis_id=panel.TICKS,
            input_job_id=job_id, snapshot_id=summary["snapshot_id"], snapshot_sha256=summary["snapshot_sha256"],
            budget=dict(max_cpu_seconds=1, max_elapsed_seconds=120, max_artifact_bytes=30000)))
        assert status == 202
        service.tick()
        service.tick()
        report = client.call("get_summary", resource_id=receipt["job_id"])[1]
        assert report["audit_state"] == "verified_complete"


def test_revoking_grant_holds_and_denies_receipt(tmp_path):
    path = tmp_path / "policy.json"
    data = owner_policy(path)
    with Coordinator(tmp_path / "store", Policy(path), clock=lambda: NOW, revision=REVISION) as service, http(service) as (client, _):
        receipt, submit = accept(service, client)
        data["grants"].clear()
        path.write_bytes(wire.encode(data))
        service.tick()
        assert client.call("submit_experiment", body=submit)[0] == 403
        assert client.call("get_command", resource_id=receipt["command_id"])[0] == 403
        job = client.call("get_job", resource_id=receipt["job_id"])[1]
        assert job["state"] == "held" and job["progress"]["committed_rows"] == 0


def test_corrupt_batch_quarantines(tmp_path):
    path = tmp_path / "policy.json"
    owner_policy(path)
    with Coordinator(tmp_path / "store", Policy(path), clock=lambda: NOW, revision=REVISION) as service, http(service) as (client, _):
        receipt, _ = accept(service, client)
        service.tick()
        service.tick()
        with service.transaction():
            service.db.execute("UPDATE batches SET rows=?", (b"[]",))
        service.tick()
        job_id = receipt["job_id"]
        assert client.call("get_job", resource_id=job_id)[1]["state"] == "quarantined"
        assert client.call("get_summary", resource_id=job_id)[0] == 404


def test_validation_and_relay_assertion(tmp_path):
    path = tmp_path / "policy.json"
    owner_policy(path)
    key = b"x" * 32
    with Coordinator(tmp_path / "store", Policy(path), clock=lambda: NOW, revision=REVISION) as service, http(service, key) as (client, _):
        target = wire.MOUNT + "/status"
        def request(target, header):
            try:
                with urlopen(Request(client.base + target, headers={ASSERTION: header}), timeout=2) as response:
                    return response.status
            except HTTPError as error:
                with error:
                    return error.code
        auth = assertion(key, "researcher", "GET", target, b"", NOW)
        assert request(wire.MOUNT + "/capabilities", auth) == 401
        assert request(target, auth) == 200
        assert request(target, auth) == 401
        assert client.call("research_status")[0] == 401
    with pytest.raises(wire.Error, match="unique keys"):
        wire.decode(b'{"request_id":1,"request_id":2}')
    with pytest.raises(wire.Error, match="Route unavailable"):
        wire.operation("GET", wire.MOUNT + "/jobs/%2e%2e")
    spec = copy.deepcopy(proposal())
    spec["parameters"]["fields_per_founder"] = 2
    with pytest.raises(wire.Error, match="fields_per_founder"):
        wire.validate({"$ref": "#/components/schemas/PanelProposal"}, spec)


def test_delegation_is_owner_local_read_only(tmp_path):
    path = tmp_path / "policy.json"
    data = owner_policy(path)
    with Coordinator(tmp_path / "store", Policy(path), clock=lambda: NOW, revision=REVISION) as service, http(service) as (client, other):
        receipt, _ = accept(service, client)
        job_id = receipt["job_id"]
        data["read_access"] = {"other": [job_id]}
        path.write_bytes(wire.encode(data))
        job = other.call("get_job", resource_id=job_id)[1]
        assert other.call("list_jobs")[1]["items"] == [job]
        assert other.call("poll_events", query={"job_id": job_id})[1]["items"][0]["job_id"] == job_id
        assert other.call("get_command", resource_id=receipt["command_id"])[0] == 404
        assert other.call("control_job", resource_id=job_id, body=dict(
            request_id="other-control-001", expected_revision=job["revision"],
            action="cancel", reason="fixture test"))[0] == 404



def test_relay_round_trip_and_host_loss(tmp_path, monkeypatch):
    from . import transport

    path = tmp_path / "policy.json"
    owner_policy(path)
    monkeypatch.setattr(transport.time, "time", lambda: NOW)
    key = b"x" * 32
    with Coordinator(tmp_path / "store", Policy(path), clock=lambda: NOW, revision=REVISION) as service:
        with http(service, key) as (upstream, _):
            dispatch = transport.relay_dispatch(Policy(path), key, upstream.base)
            with serve_on(("127.0.0.1", 0), dispatch) as relay:
                thread = Thread(target=relay.serve_forever)
                thread.start()
                try:
                    client = Client(f"http://127.0.0.1:{relay.server_port}", "researcher")
                    accepted, submit = accept(service, client)
                    assert client.call("submit_experiment", body=submit) == (202, accepted)
                finally:
                    relay.shutdown()
                    thread.join()
        with serve_on(("127.0.0.1", 0), dispatch) as relay:
            thread = Thread(target=relay.serve_forever)
            thread.start()
            try:
                disconnected = Client(f"http://127.0.0.1:{relay.server_port}", "researcher")
                assert disconnected.call("research_status")[0] == 503
                for _ in range(4):
                    service.tick()
                saved = service.row("jobs", "researcher", accepted["job_id"])
                assert saved["state"] == "completed"
            finally:
                relay.shutdown()
                thread.join()


def test_killed_writer_leaves_only_committed_transaction(tmp_path):
    import signal
    import subprocess
    import sys

    path = tmp_path / "policy.json"
    owner_policy(path)
    root = tmp_path / "store"
    script = """
import os, signal, sys
from examples.research.duet.autopilot.gateway.coordinator import Coordinator
from examples.research.duet.autopilot.gateway.policy import Policy
with Coordinator(sys.argv[1], Policy(sys.argv[2])) as service:
    with service.transaction():
        service.db.execute("INSERT INTO metadata VALUES('sealed','yes')")
    with service.transaction():
        service.db.execute("INSERT INTO metadata VALUES('torn','no')")
        os.kill(os.getpid(), signal.SIGKILL)
"""
    stopped = subprocess.run([sys.executable, "-c", script, root, path], timeout=10)
    assert stopped.returncode == -signal.SIGKILL
    with Coordinator(root, Policy(path), revision=REVISION) as service:
        assert dict(service.db.execute("SELECT * FROM metadata")) == {"sealed": "yes"}


def test_held_job_expires_without_releasing_its_cumulative_cost(tmp_path):
    path = tmp_path / "policy.json"
    data = owner_policy(path)
    now = NOW
    with Coordinator(tmp_path / "store", Policy(path), clock=lambda: now, revision=REVISION) as service, http(service) as (client, _):
        receipt, _ = accept(service, client)
        data["emergency_stop"] = True
        path.write_bytes(wire.encode(data))
        service.tick()
        job_id = receipt["job_id"]
        assert client.call("get_job", resource_id=job_id)[1]["state"] == "held"
        now += 121
        service.tick()
        job = client.call("get_job", resource_id=job_id)[1]
        assert job["state"] == "failed"
        assert job["terminal_reason"] == "deadline_expired"
        assert service.row("jobs", "researcher", job_id)["grant_id"] == "owner-grant"


def test_relay_can_use_proxy_owned_unix_listener(tmp_path):
    import socket
    from .transport import serve_activated

    def dispatch(handler, target, spec, identifier, query):
        assert spec["operationId"] == "research_status"
        return 200, b'{"ok":true}', None

    path = tmp_path / "relay.sock"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(path))
        listener.listen()
        with serve_activated(listener, dispatch) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                    client.settimeout(3)
                    client.connect(str(path))
                    request = f"GET {wire.MOUNT}/status HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
                    client.sendall(request.encode("ascii"))
                    response = client.makefile("rb").read()
                    assert response.startswith(b"HTTP/1.1 200")
                    assert response.endswith(b'{"ok":true}')
            finally:
                server.shutdown()
                thread.join()


def test_relay_reports_authorization_presence_without_credential(tmp_path):
    from .transport import relay_dispatch

    path = tmp_path / "policy.json"
    owner_policy(path)
    dispatch = relay_dispatch(Policy(path, relay=True), b"x" * 32, "http://127.0.0.1:1")
    with serve_on(("127.0.0.1", 0), dispatch) as relay:
        thread = Thread(target=relay.serve_forever)
        thread.start()
        try:
            target = f"http://127.0.0.1:{relay.server_port}{wire.MOUNT}/status"
            for header, expected in ((None, "missing"), ("Basic invalid", "malformed"),
                                     ("Bearer invalid-private-value", "received")):
                headers = {"Authorization": header} if header else {}
                with pytest.raises(HTTPError) as caught:
                    urlopen(Request(target, headers=headers), timeout=2)
                with caught.value as response:
                    assert response.status == 401
                    assert response.headers["X-Research-Authorization"] == expected
                    data = response.read()
                    assert json.loads(data)["code"] == "authentication_required"
                    assert b"invalid-private-value" not in data
        finally:
            relay.shutdown()
            thread.join()


def test_correlated_authentication_diagnostic(tmp_path, monkeypatch, capsys):
    from . import transport

    path = tmp_path / "policy.json"
    owner_policy(path)
    monkeypatch.setattr(transport.time, "time", lambda: NOW)
    dispatch = transport.relay_dispatch(Policy(path, relay=True), b"x" * 32, "http://127.0.0.1:1")
    with serve_on(("127.0.0.1", 0), dispatch) as relay:
        thread = Thread(target=relay.serve_forever)
        thread.start()
        try:
            target = f"http://127.0.0.1:{relay.server_port}{wire.MOUNT}/status"
            for token, expected_status, match in (("bad-token", 401, "no"), ("researcher", 503, "yes")):
                headers = {"Authorization": "Bearer " + token, "X-Research-Probe": "fixture-probe"}
                with pytest.raises(HTTPError) as caught:
                    urlopen(Request(target, headers=headers), timeout=2)
                with caught.value as response:
                    assert response.status == expected_status
                    assert response.headers["X-Research-Probe"] == "fixture-probe"
                    assert response.headers["X-Research-Credential-Match"] == match
                    assert response.headers["X-Research-Token-Length"] == str(len(token))
            logs = capsys.readouterr().err
            assert "id=fixture-probe" in logs
            assert "bad-token" not in logs and "researcher" not in logs
        finally:
            relay.shutdown()
            thread.join()


def test_dashboard_assets_csp_and_dom_contract(tmp_path):
    from html.parser import HTMLParser
    import re
    from .transport import relay_dispatch

    class Inspector(HTMLParser):
        def __init__(self):
            super().__init__()
            self.ids = set()
            self.scripts = []
            self.inline_handlers = []
            self.untyped_buttons = []

        def handle_starttag(self, tag, attrs):
            mapping = dict(attrs)
            if "id" in mapping:
                self.ids.add(mapping["id"])
            if tag == "script":
                self.scripts.append(mapping.get("src"))
            if tag == "button" and mapping.get("type") not in {"button", "submit"}:
                self.untyped_buttons.append(mapping.get("id") or "<anonymous>")
            for attr_name in mapping:
                if attr_name.lower().startswith("on"):
                    self.inline_handlers.append((tag, attr_name))

    path = tmp_path / "policy.json"
    data = owner_policy(path)
    data["dashboard_origin"] = "https://pmcontrolworkbench.com"
    path.write_bytes(wire.encode(data))
    dispatch = relay_dispatch(Policy(path, relay=True), b"x" * 32, "http://127.0.0.1:1")
    with serve_on(("127.0.0.1", 0), dispatch) as relay:
        thread = Thread(target=relay.serve_forever)
        thread.start()
        try:
            base = f"http://127.0.0.1:{relay.server_port}{wire.MOUNT}"
            with urlopen(base + "/dashboard", timeout=2) as html_res:
                assert html_res.status == 200
                assert "default-src 'none'" in html_res.headers["Content-Security-Policy"]
                assert "form-action 'none'" in html_res.headers["Content-Security-Policy"]
                html = html_res.read().decode("utf-8")
            with urlopen(base + "/dashboard.js", timeout=2) as js_res:
                assert js_res.status == 200
                assert js_res.headers["Content-Type"].startswith("text/javascript")
                js = js_res.read().decode("utf-8")
        finally:
            relay.shutdown()
            thread.join()

    parsed = Inspector()
    parsed.feed(html)
    assert parsed.scripts == ["dashboard.js"]
    assert not parsed.inline_handlers
    assert not parsed.untyped_buttons
    assert "http://" not in html and "https://" not in html and "data:" not in html
    for forbidden in ("innerHTML", "outerHTML", "insertAdjacentHTML", "localStorage", "sessionStorage", "document.cookie"):
        assert forbidden not in js

    dynamic_field_ids = {"question", "hypothesis", "alternative", "prediction", "falsifier"}
    referenced_ids = set(re.findall(r'\bel\("([A-Za-z0-9_-]+)"\)', js))
    assert referenced_ids - dynamic_field_ids <= parsed.ids
