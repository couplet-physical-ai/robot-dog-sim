"""Simulation state for the standalone kinematic model."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any

# Joint labels for this synthetic four-legged model: FR, FL, RR, RL legs; hip, thigh, calf per leg.
JOINT_NAMES: tuple[str, ...] = tuple(
    f"{leg}_{joint}_joint"
    for leg in ("FR", "FL", "RR", "RL")
    for joint in ("hip", "thigh", "calf")
)


class Mode(StrEnum):
    """Coarse posture/locomotion mode of the simulated robot."""

    LYING = "lying"
    STANDING_UP = "standing_up"
    STANDING = "standing"
    WALKING = "walking"
    LYING_DOWN = "lying_down"
    FAULT = "fault"


class SimHealth(StrEnum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    FAULTED = "faulted"


@dataclass(frozen=True)
class Pose2D:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0


@dataclass(frozen=True)
class Twist2D:
    """Planar body-frame velocity: forward, lateral, yaw rate."""

    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0


@dataclass(frozen=True)
class SimState:
    """One immutable snapshot of a simulated Go2.

    ``observed_at`` uses the deterministic simulation clock.
    """

    backend: str
    sim_time: float
    observed_at: float
    sequence: int
    pose: Pose2D
    body_height_m: float
    velocity: Twist2D
    command: Twist2D
    joints: tuple[float, ...]
    battery_percent: float
    mode: Mode
    health: SimHealth
    faults: tuple[str, ...] = ()
    telemetry_frozen: bool = False
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["joints"] = dict(zip(JOINT_NAMES, self.joints, strict=True))
        value["mode"] = self.mode.value
        value["health"] = self.health.value
        value["faults"] = list(self.faults)
        return value
