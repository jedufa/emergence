"""Refuse incomplete CUDA runs even if pytest or a launcher exits cleanly."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.engine_audit import verify_device as device


def test_selectors_have_corresponding_tests():
    from engine.perf.cuda_full_evolution_v2.workhorse.contract import (
        workhorse_backend_v2, workhorse_shape_v2,
    )

    assert workhorse_shape_v2(device.SHAPE)
    for backend in device.BACKENDS:
        assert workhorse_backend_v2(backend).backend_id == backend
    for node in (*device.W32, *device.WORKHORSE, *device.ADDITIONAL, *device.SECONDARY):
        module, _, name = node.partition("::")
        tree = ast.parse((device.ROOT / module).read_bytes())
        functions = [f.name for f in tree.body if isinstance(f, ast.FunctionDef)]
        if name:
            assert name.split("[")[0] in functions, node
        else:
            assert any(n.startswith("test_") for n in functions), node


@pytest.mark.parametrize("problem", ("", "<skipped/>", "<error/>", "<failure/>"))
def test_incomplete_or_skipped_comparisons(tmp_path, problem):
    xml = tmp_path / "run.xml"
    node = "tests/test_part.py::test_pair"
    xml.write_text('<testsuite><testcase classname="tests.test_part" name="test_pair[1]">'
                   + problem + '</testcase></testsuite>')
    with pytest.raises(ValueError):
        device._passing_cases(xml, (node, "tests/test_part.py::test_other"))
    if problem:
        with pytest.raises(ValueError):
            device._passing_cases(xml, (node,))
    else:
        assert device._passing_cases(xml, (node,)) == 1
    xml.write_text("<testsuite/>")
    with pytest.raises(ValueError):
        device._passing_cases(xml, (node,))


@pytest.mark.parametrize("tool,clean,failed", (
    ("memcheck", "ERROR SUMMARY: 0 errors", "ERROR SUMMARY: 1 error"),
    ("racecheck", "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)",
     "RACECHECK SUMMARY: 1 hazard displayed (0 errors, 1 warning)"),
))
def test_all_sanitizer_results_required(tmp_path, monkeypatch, tool, clean, failed):
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k never")
    result = ""

    def fake_run(command, cwd, env, stdout, stderr):
        assert cwd == device.ROOT
        assert env["GPU_BUILD"] == "new" and "PYTEST_ADDOPTS" not in env
        assert command[0:3] == ["compute-sanitizer", "--tool", tool]
        assert "--error-exitcode" in command
        xml = Path(command[command.index("--junitxml") + 1])
        xml.write_text('<testsuite><testcase classname="test_part" name="test_kernel"/></testsuite>')
        stdout.write(result.encode())
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(device.subprocess, "run", fake_run)
    args = (("test_part.py::test_kernel",), {"GPU_BUILD": "new"}, tool)
    with pytest.raises(ValueError, match="lacks"):
        device._check(tmp_path, "empty", *args)
    result = f"========= {failed}\n========= {clean}\n"
    with pytest.raises(ValueError, match="nonzero"):
        device._check(tmp_path, "bad", *args)
    result = f"========= {clean}\n"
    assert device._check(tmp_path, "ok", *args)["passed"] == 1


def test_controller_abi_needs_real_nonempty_objects(tmp_path, monkeypatch):
    empty = True

    def build(command, **options):
        assert "-arch=sm_75" in command and options["check"]
        assert Path(command[command.index("-c") + 1]).is_file()
        Path(command[-1]).write_bytes(b"" if empty else b"test-object")

    monkeypatch.setattr(device.subprocess, "run", build)
    with pytest.raises(RuntimeError, match="No object"):
        device._controller_objects(tmp_path, (7, 5))
    empty = False
    output = tmp_path / "objects"
    output.mkdir()
    assert len(device._controller_objects(output, (7, 5))) == 3


def test_one_parameter_per_selector_cannot_pass_a_full_route(tmp_path):
    import xml.etree.ElementTree as ET

    for nodes, count in device.EXPECTED_COUNTS.items():
        suite = ET.Element("testsuite")
        for selector in nodes:
            path, _, name = selector.partition("::")
            ET.SubElement(suite, "testcase", classname=Path(path).stem,
                          name=name or "test_one")
        assert len(nodes) < count
        report = tmp_path / "partial.xml"
        ET.ElementTree(suite).write(report)
        with pytest.raises(ValueError, match="incomplete parameter"):
            device._passing_cases(report, nodes)
        for _ in range(count - len(nodes)):
            ET.SubElement(suite, "testcase", **suite[0].attrib)
        ET.ElementTree(suite).write(report)
        with pytest.raises(ValueError, match="duplicate"):
            device._passing_cases(report, nodes)
