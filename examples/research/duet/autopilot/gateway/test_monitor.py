"""Host telemetry is available to read-only credentials with admission closed."""
from pathlib import Path
from unittest.mock import patch
import subprocess

from . import monitor, wire
from .coordinator import Coordinator
from .policy import Policy
from .test_gateway import NOW, REVISION, owner_policy, http


def test_read_only_monitoring_is_independent_of_submission(tmp_path):
    path = tmp_path / "policy.json"
    policy = owner_policy(path)
    policy["principals"]["researcher"]["scopes"] = ["read"]
    policy["fixtures_enabled"] = False
    policy["admission_enabled"] = False
    path.write_bytes(wire.encode(policy))
    fixture = dict(available=True, gpus=[dict(index=0, uuid="PRIVATE-GPU-ID", model="fixture",
                   utilization_percent=96, temperature_c=60, vram_used_bytes=100,
                   vram_free_bytes=200, vram_total_bytes=300)],
                   processes=[dict(pid=99999999, gpu_uuid="PRIVATE-GPU-ID",
                              process_name="/private/location/native-gpu", vram_used_bytes=100)],
                   process_query_complete=True)
    power = subprocess.CompletedProcess([], 0, "PRIVATE-GPU-ID, 75.5, 120\n")
    with patch.object(monitor.manager, "collect_gpu", return_value=fixture), patch.object(
            monitor.manager, "_run_command", autospec=True, return_value=power):
        snapshot = monitor.sample(policy, NOW)
    wire.validate({"$ref":"#/components/schemas/HostMonitoring"}, snapshot)
    assert b"PRIVATE-GPU-ID" not in wire.encode(snapshot)
    assert b"/private/" not in wire.encode(snapshot)
    assert snapshot["devices"][0]["power_watts"] == 75.5
    with Coordinator(tmp_path / "state", Policy(path), clock=lambda: NOW, revision=REVISION) as service, http(service) as (client, _):
        service.monitoring = snapshot
        service.tick()
        status, response = client.call("research_status")
        assert status == 200 and response["monitoring"]["processes"][0]["name"] == "native-gpu"
        assert response["resources"]["gpu_available"] is True
        assert response["resources"]["admission_enabled"] is False
        assert response["resources"]["gpu_lease_state"] == "disabled"
