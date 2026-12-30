"""Regression test entrypoint under tests/ for the ERG gateway human dashboard."""
from pathlib import Path

from examples.research.duet.autopilot.gateway.test_gateway import (
    test_dashboard_assets_csp_and_dom_contract,
)


def test_erg_gateway_dashboard_contract(tmp_path: Path) -> None:
    test_dashboard_assets_csp_and_dom_contract(tmp_path)
