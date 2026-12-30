"""宛先判定のシナリオ評価（#57）。``robot_app/scenarios/*.yaml`` を全件、決定的に検証する。"""

from __future__ import annotations

from pathlib import Path

import pytest

from reachy_front.harness.scenarios import Scenario, load_scenarios, run_scenario
from reachy_front.social.floor import make_decider

SCENARIO_DIR = Path(__file__).resolve().parent.parent / "scenarios"
SCENARIOS = load_scenarios(SCENARIO_DIR)


def test_there_are_at_least_twenty_scenarios():
    assert len(SCENARIOS) >= 20
    assert len({s.name for s in SCENARIOS}) == len(SCENARIOS)


@pytest.mark.parametrize("sc", SCENARIOS, ids=lambda s: s.name)
def test_scenario(sc: Scenario):
    result = run_scenario(sc, make_decider())
    assert result.ok, f"{sc.source}: {result.failures}（{sc.description}）"
