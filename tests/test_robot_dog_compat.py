from __future__ import annotations

import pytest

from robot_dog_sim.sim import KinematicGo2, empty_world


def _compatibility_types():
    pytest.importorskip(
        "robot_dog", reason="install the robot-dog extra to test the public bridge"
    )
    from robot_dog.adapters.fake import FakeRobotAdapter
    from robot_dog.domain.telemetry import RobotTelemetry
    from robot_dog_sim.adapters.robot_dog import SimulationTelemetryReader

    return FakeRobotAdapter, RobotTelemetry, SimulationTelemetryReader


def test_public_fake_and_simulation_readers_share_typed_telemetry():
    FakeRobotAdapter, RobotTelemetry, SimulationTelemetryReader = _compatibility_types()
    readers = (
        FakeRobotAdapter(),
        SimulationTelemetryReader(KinematicGo2(empty_world())),
    )

    for reader in readers:
        sample = reader.read_telemetry()
        assert isinstance(sample, RobotTelemetry)
        assert 0.0 <= sample.battery_percent <= 100.0


def test_simulation_clock_and_frozen_samples_preserve_freshness_semantics():
    _, _, SimulationTelemetryReader = _compatibility_types()
    backend = KinematicGo2(empty_world())
    reader = SimulationTelemetryReader(backend)
    backend.step(0.25)
    sample = reader.read_telemetry()

    assert sample.observed_at == backend.clock.monotonic()
    assert sample.freshness(backend.clock.monotonic(), 0.1).is_fresh

    backend.freeze_telemetry(True)
    backend.step(0.5)
    frozen = reader.read_telemetry()
    assert frozen.observed_at < backend.clock.monotonic()
    assert not frozen.freshness(backend.clock.monotonic(), 0.1).is_fresh
