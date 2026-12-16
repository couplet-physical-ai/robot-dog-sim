"""Structural interfaces for deterministic in-process simulation backends."""

from __future__ import annotations

from typing import Protocol

from .state import SimState
from .world import World


class SimulationClock(Protocol):
    """Clock provided by an in-process simulation."""

    def monotonic(self) -> float: ...


class SimBackend(Protocol):
    """Interface implemented by a software-only simulated robot model."""

    name: str

    @property
    def clock(self) -> SimulationClock: ...

    @property
    def world(self) -> World: ...

    def snapshot(self) -> SimState: ...

    def ground_truth(self) -> SimState: ...

    def step(self, dt: float) -> SimState: ...

    def set_velocity(self, vx: float, vy: float, wz: float) -> None: ...

    def stop(self) -> None: ...

    def stand_up(self) -> None: ...

    def stand_down(self) -> None: ...

    def recover(self) -> None: ...

    def reset(self) -> None: ...

    def freeze_telemetry(self, frozen: bool) -> None: ...

    def set_battery(self, percent: float) -> None: ...

    def close(self) -> None: ...
