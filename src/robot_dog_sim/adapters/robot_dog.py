"""Read-only telemetry bridge to the public ``robot-dog`` safety API.

Install the optional ``robot-dog`` extra to use this adapter. The simulator's
own in-process commands are not forwarded to a robot adapter or transport.
"""

from __future__ import annotations

from robot_dog.domain.health import HealthStatus
from robot_dog.domain.telemetry import RobotTelemetry
from robot_dog.ports.telemetry import TelemetryReader

from ..sim.backend import SimBackend


class SimulationTelemetryReader(TelemetryReader):
    """Expose a simulated backend as public ``robot-dog`` telemetry only.

    Observations keep the simulation's monotonic clock domain. The public
    safety application can therefore evaluate sample freshness against that
    same simulated clock without relying on wall time.
    """

    def __init__(self, backend: SimBackend) -> None:
        self._backend = backend

    def read_telemetry(self) -> RobotTelemetry:
        state = self._backend.snapshot()
        return RobotTelemetry(
            observed_at=state.observed_at,
            battery_percent=state.battery_percent,
            health=HealthStatus(state.health.value),
        )
