"""Non-dispatching checks of request validation, compilation and Launchpad admission."""
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from eiel_composition import science_instrument_cli
from engine.campaigns.execution_front_door_v1 import (
    _execution_authority_scope_v1, _profile_registry_for_plan_v1, _resolve_compiled_plan,
)
from engine.campaigns.preflight import preflight_campaign
from engine.campaigns.providers import ExecutionProviderRegistryV1

from . import provider, science


SAMPLE = Path(__file__).with_name("request.json")


def request(**changes):
    return dict(json.loads(SAMPLE.read_bytes()), **changes)


@pytest.mark.parametrize("changes", [
    {"schema_version": "v0"}, {"backend": "gpu"}, {"arms": ["other"]}, {"arms": []},
    {"arms": ["masked", "masked"]}, {"origins": [1, 1]}, {"origins": [2**31]},
    {"trace": 1}, {"d4": "yes"}, {"states": 3}, {"states": 4.0}, {"cost": -1},
    {"total_ticks": 0}, {"checkpoint_ticks": [4, 3]}, {"checkpoint_ticks": [0]},
    {"checkpoint_ticks": [96]}, {"checkpoint_ticks": [3, 3]},
    {"checkpoint_ticks": list(range(1, 34))}, {"field": False}, {"world_size": 16},
    {"gap_ticks": []}, {"gap_ticks": [257]}, {"gap_ticks": [1]*17},
    {"origins": list(range(1, 66))}, {"workers": 2, "backend": "cuda"},
    {"dispatch_ticks": 65}, {"wall_seconds": 601}, {"batch_size": 33},
    {"total_ticks": 2048}, {"command": "ignored"}, {"source": ""}, {"gpu_fallback": True},
])
def test_bad_request_rejected_before_queuing(changes):
    with pytest.raises(ValueError):
        science.validate(request(**changes))


def test_identity_and_boundaries():
    a = request()
    b = request(backend="cuda", trace=False, checkpoint_ticks=[], batch_size=4, dispatch_ticks=1)
    assert science.semantic_sha256(a) == science.semantic_sha256(b)
    assert science.execution_sha256(a) != science.execution_sha256(b)
    for name in science.EXECUTION | science.SCIENCE:
        partial = a.copy()
        del partial[name]
        with pytest.raises(ValueError):
            science.validate(partial)
    for changes in (dict(arms=["active"]), dict(origins=[3]), dict(cost=8),
                    dict(d4=False), dict(states=8), dict(gap_ticks=[256]), dict(field=1)):
        assert science.semantic_sha256(a) != science.semantic_sha256(request(**changes))
    clone = science.validate(a)
    clone["origins"].append(1)
    assert a == request()
    edge = request(total_ticks=2048, origins=[2**31-1], arms=["active"], workers=4,
                   checkpoint_ticks=list(range(1, 33)), states=2, cost=0, gap_ticks=[1])
    assert science.validate(edge) == edge


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_science_cli(backend, capsys):
    for command in ("validate", "plan"):
        assert science_instrument_cli.main([command, str(SAMPLE), "--backend", backend]) == 0
        data = json.loads(capsys.readouterr().out)
        assert data["execution_started"] is False
        assert data["qualification_status"] == "UNQUALIFIED"
        assert data["semantic_sha256"] == science.semantic_sha256(request())
        assert data["execution_sha256"] == science.execution_sha256(request(backend=backend))
        if command == "plan":
            assert data["plan"]["resolved_profile"] == data["route_id"]
            assert data["plan"]["execution"]["checkpoint_ticks"] == [3, 4, 27, 61, 96]


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_real_compilation_and_offline_preflight(backend, tmp_path):
    """Only the physical VRAM detector is synthetic. No execution or device call."""
    req = request(backend=backend)
    (tmp_path / "campaign.json").write_text(json.dumps(provider.campaign(req, tmp_path)))
    launch = provider.execution_request(tmp_path)
    plan, _, _, explicit = _resolve_compiled_plan(launch, repo_root=science.REPO)
    assert explicit and plan == provider.compile_plan(req, tmp_path)
    assert plan["execution"]["total_ticks"] == req["total_ticks"]
    assert plan["cells"][0]["parameters"]["execution_sha256"] == science.execution_sha256(req)
    assert _execution_authority_scope_v1(
        purpose=launch.purpose, plan=plan) == "engineering_unqualified_real_use"
    registry = ExecutionProviderRegistryV1()
    bound = provider.Provider(req)
    registry.register(bound)
    options = dict(registry=_profile_registry_for_plan_v1(plan), provider_registry=registry,
                   engineering_mode=True, enforce_storage_admission=False)
    result = preflight_campaign(plan, cuda_memory_detector=lambda: (5*1024**3, 6*1024**3), **options)
    assert result["ready_for_execution"], result["reasons"]
    assert result["execution_authority_scope"] == "engineering_unqualified_real_use"
    if backend == "cuda":
        denied = preflight_campaign(plan, cuda_memory_detector=lambda: (1, 6*1024**3), **options)
        assert not denied["ready_for_execution"]
    batch_id = plan["physical_batches"][0]["batch_id"]
    attack = deepcopy(plan)
    attack["cells"][0]["parameters"]["execution_sha256"] = "0"*64
    with pytest.raises(ValueError):
        bound.translate_batch(attack, batch_id)
    row = bound.translate_batch(plan, batch_id)
    attack = deepcopy(plan)
    attack["artifacts"]["source_0"]["sha256"] = "0"*64
    with pytest.raises(ValueError):
        bound.readiness_reasons(attack, row)


def test_lost_admission_preserves_exact_request_and_never_switches_backend(tmp_path):
    from eiel_composition import science_request_v1_front_door as front

    with (patch.object(front, "DEFAULT_SCIENCE_RUNTIME_ROOT", tmp_path),
          patch.object(provider, "_gateway_state", return_value=tmp_path),
          patch.object(provider, "_lease_and_execute", return_value=dict(
              ok=False, status="wait_resource", warnings=["gpu_device_reserved"])) as launch):
        bound = []
        req = request(backend="cuda")
        first = science.run(req, on_start=bound.append)
        assert first["ok"] is False and first["cleanup"] == "PRESERVED"
        assert str(bound[0]) == first["runtime_root"]
        for bad in (request(), dict(req, cost=8), dict(req, trace=False)):
            with pytest.raises(ValueError):
                science.run(bad, resume_root=bound[0])
        assert launch.call_count == 1
        second = science.run(req, resume_root=bound[0])
        assert first["execution_sha256"] == second["execution_sha256"]
        assert launch.call_count == 2


def test_report_recovery_without_launch(tmp_path):
    from eiel_composition import science_request_v1_front_door as front
    from .test_investigate import panel, worlds
    from .investigate import assess

    req = panel()
    rows = worlds(req)
    payload = dict(result=dict(worlds=rows), assessment=assess(req, rows))
    with (patch.object(front, "DEFAULT_SCIENCE_RUNTIME_ROOT", tmp_path),
          patch.object(provider, "_lease_and_execute", side_effect=AssertionError),
          patch.object(provider, "_retire", return_value="COMPLETED"),
          patch("subprocess.check_output", return_value="1"*40)):
        root = tmp_path / "duet-d2" / ("d2-" + "0"*32)
        root.parent.mkdir()
        receipt = dict(science.inspect_request(req), campaign_id=root.name,
                       source_revision="1"*40, status="COMPLETED", execution_started=True)
        body = provider._report(req, receipt, payload, receipt["source_revision"])
        root.with_suffix(".md").write_text(body)
        recovered = science.run(req, resume_root=root.name)
        assert recovered["ok"]
        assert recovered["assessment"] == payload["assessment"]
        assert recovered["result"] == payload["result"]
        root.with_suffix(".md").write_text(body.replace('"paid":0', '"paid":1'))
        assert not science.run(req, resume_root=root.name)["ok"]


def test_transient_live_reference_only():
    from engine.campaigns import report_only_closeout
    from engine.campaigns.root_retirement import RootRetirementError

    with (patch.object(report_only_closeout, "closeout_report_only_run_v1", side_effect=[
            RootRetirementError("live process references block retirement"),
            {"status": "COMPLETED"}, RootRetirementError("changed inventory")]) as retire,
          patch.object(provider.time, "sleep") as pause):
        args = (Path("attempt"), "report", "1"*40)
        assert provider._retire(*args) == "COMPLETED"
        assert retire.call_args_list[0] == retire.call_args_list[1]
        with pytest.raises(RootRetirementError, match="changed inventory"):
            provider._retire(*args)
        pause.assert_called_once_with(1)


def test_compact_checkpoint_budget_and_retirement_guard():
    from engine.campaigns import report_only_closeout

    req = request(trace=False, total_ticks=2048, origins=list(range(1, 65)),
                  arms=list(science.ARMS[:4]), checkpoint_ticks=list(range(1, 33)))
    assert science.validate(req) == req  # 64 * 4 * 32 = 8192
    with pytest.raises(ValueError, match="8192"):
        science.validate(dict(req, arms=list(science.ARMS)))
    with patch.object(report_only_closeout, "closeout_report_only_run_v1") as close:
        with pytest.raises(ValueError, match="replay envelope"):
            provider._retire(Path("attempt"), "é" * (480 * 1024 + 1), "1"*40)
        close.assert_not_called()


@pytest.mark.parametrize("trace,ticks,points", [(True, 5, 4), (False, 2048, 21)])
def test_extreme_panel_fits_canonical_report_reader(trace, ticks, points):
    """Max assignments, long decimal counters, full focal histories and EIMF."""
    from .investigate import assess

    req = request(origins=list(range(2_000_000_000, 2_000_000_064)),
                  total_ticks=ticks, checkpoint_ticks=list(range(ticks-points, ticks)),
                  states=8, trace=trace)
    history = [
        dict(tick=t, uid=1, cue=-1, feedback=0, observed_feedback=0, state_before=0,
             state_after=0, action=5, masked_action=5, energy_before=-(2**63),
             energy_after=-(2**63), alive=True, genome=[0]*96)
        for t in range(ticks) if trace
    ]
    worlds = [
        dict(origin=o, arm=arm, ticks=ticks, physical_ticks=ticks, alive=506,
             births=2**63-1, deaths=2**63-1, paid=2**63-1, mutations=2**63-1,
             controller_mutations=2**63-1, digest="d"*64, history=history,
             checkpoints={str(t): "e"*64 for t in req["checkpoint_ticks"]},
             trajectory=["f"*64]*ticks if trace else [])
        for o in req["origins"] for arm in req["arms"]
    ]
    result = dict(worlds=worlds)
    receipt = science.inspect_request(req)
    panel = dict(result=result, assessment=assess(req, worlds))
    body = provider._report(req, receipt, panel, "1"*40)
    assert len(body.encode("utf-8")) < 944 * 1024  # reserve room for timings and hashes
