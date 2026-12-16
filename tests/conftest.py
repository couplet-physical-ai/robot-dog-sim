from __future__ import annotations

import pytest

from robot_dog_sim.sim import KinematicGo2, empty_world


@pytest.fixture
def robot() -> KinematicGo2:
    return KinematicGo2(empty_world())
