"""A deterministic, CPU-only kinematic Go2.

This is a *kinematic* model: the body follows the commanded planar velocity
through acceleration limits, and the legs are animated from a trot phase for
display only.  There is no contact dynamics, slipping, or falling.  It provides a deterministic in-process model for software experiments and tests only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from .state import JOINT_NAMES, Mode, Pose2D, SimHealth, SimState, Twist2D
from .world import World, lab_world

_STAND_JOINTS = {"hip": 0.1, "thigh": 0.8, "calf": -1.5}
_LIE_JOINTS = {"hip": 0.0, "thigh": 1.25, "calf": -2.7}
_TROT_OFFSET = {"FR": 0.0, "RL": 0.0, "FL": math.pi, "RR": math.pi}


@dataclass(frozen=True)
class Go2KinematicParams:
    """Envelope of the simulated robot itself (not a hardware claim)."""

    max_forward_mps: float = 1.5
    max_lateral_mps: float = 0.8
    max_yaw_rad_s: float = 2.0
    linear_accel_mps2: float = 2.0
    yaw_accel_rad_s2: float = 6.0
    command_timeout_s: float = 0.5
    body_radius_m: float = 0.35
    stand_height_m: float = 0.32
    lie_height_m: float = 0.08
    posture_duration_s: float = 1.2
    gait_hz: float = 2.2
    max_substep_s: float = 0.01
    drain_lying_pct_s: float = 0.004
    drain_standing_pct_s: float = 0.015
    drain_per_mps_pct_s: float = 0.01
    degraded_battery_pct: float = 10.0


class SimTimeClock:
    """Monotonic clock that reads the backend's simulation time."""

    def __init__(self, backend: KinematicGo2) -> None:
        self._backend = backend

    def monotonic(self) -> float:
        return self._backend.sim_time


def _approach(value: float, target: float, max_delta: float) -> float:
    return value + max(-max_delta, min(max_delta, target - value))


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class KinematicGo2:
    """In-process kinematic backend; implements :class:`SimBackend`."""

    name = "kinematic"
    # It can turn on the spot (the follower's arcs shrink to a pivot when it
    # slows them), so routes need no turning room.
    turn_radius_m = 0.0

    def __init__(
        self,
        world: World | None = None,
        params: Go2KinematicParams | None = None,
        battery_percent: float = 90.0,
        start_standing: bool = False,
    ) -> None:
        self._world = world or lab_world()
        self.params = params or Go2KinematicParams()
        self._initial_battery = battery_percent
        self._start_standing = start_standing
        self._clock = SimTimeClock(self)
        self.reset()

    # -- SimBackend -----------------------------------------------------
    @property
    def clock(self) -> SimTimeClock:
        return self._clock

    @property
    def world(self) -> World:
        return self._world

    @property
    def sim_time(self) -> float:
        return self._t

    def reset(self) -> None:
        x, y, yaw = self._world.spawn
        self._t = 0.0
        self._sequence = 0
        self._pose = Pose2D(x, y, yaw)
        self._velocity = Twist2D()
        self._command = Twist2D()
        self._command_at = -math.inf
        self._battery = float(self._initial_battery)
        self._mode = Mode.STANDING if self._start_standing else Mode.LYING
        self._posture = 1.0 if self._start_standing else 0.0
        self._phase = 0.0
        self._gait_amplitude = 0.0
        self._faults: list[str] = []
        self._frozen: SimState | None = None
        self._odometer = 0.0
        self._last = self._capture()

    def snapshot(self) -> SimState:
        return self._frozen if self._frozen is not None else self._last

    def step(self, dt: float) -> SimState:
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("dt must be finite and non-negative")
        remaining = dt
        while remaining > 1e-12:
            sub = min(remaining, self.params.max_substep_s)
            self._advance(sub)
            remaining -= sub
        self._last = self._capture()
        return self.snapshot()

    def set_velocity(self, vx: float, vy: float, wz: float) -> None:
        for value in (vx, vy, wz):
            if not math.isfinite(value):
                raise ValueError("velocity must be finite")
        p = self.params
        self._command = Twist2D(
            _clamp(vx, p.max_forward_mps),
            _clamp(vy, p.max_lateral_mps),
            _clamp(wz, p.max_yaw_rad_s),
        )
        self._command_at = self._t

    def stop(self) -> None:
        self._command = Twist2D()
        self._command_at = self._t

    def stand_up(self) -> None:
        if self._mode in (Mode.LYING, Mode.LYING_DOWN):
            self._mode = Mode.STANDING_UP

    def stand_down(self) -> None:
        self.stop()
        if self._mode in (Mode.STANDING, Mode.WALKING, Mode.STANDING_UP):
            self._mode = Mode.LYING_DOWN

    def recover(self) -> None:
        """Clear latched faults; the robot stands back up from wherever it is."""

        if self._faults:
            self._faults.clear()
            self._mode = Mode.STANDING_UP if self._posture < 1.0 else Mode.STANDING
            self._last = self._capture()

    def ground_truth(self) -> SimState:
        return self._last

    def move_obstacle(self, name: str, x: float, y: float) -> None:
        """Simulation tooling: something in the room moves (a pushed crate)."""

        self._world = self._world.with_obstacle_moved(name, x, y)

    def freeze_telemetry(self, frozen: bool) -> None:
        self._frozen = replace(self._last, telemetry_frozen=True) if frozen else None

    def set_battery(self, percent: float) -> None:
        if not 0.0 <= percent <= 100.0:
            raise ValueError("battery percent must be within 0..100")
        self._battery = float(percent)
        self._last = self._capture()

    def close(self) -> None:
        return None

    # -- model ----------------------------------------------------------
    def _advance(self, dt: float) -> None:
        p = self.params
        self._t += dt
        self._advance_posture(dt)

        mobile = self._mode in (Mode.STANDING, Mode.WALKING)
        fresh = self._t - self._command_at <= p.command_timeout_s
        target = self._command if (mobile and fresh) else Twist2D()
        v = self._velocity
        self._velocity = Twist2D(
            _approach(v.vx, target.vx, p.linear_accel_mps2 * dt),
            _approach(v.vy, target.vy, p.linear_accel_mps2 * dt),
            _approach(v.wz, target.wz, p.yaw_accel_rad_s2 * dt),
        )
        v = self._velocity

        pose = self._pose
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        nx = pose.x + (v.vx * c - v.vy * s) * dt
        ny = pose.y + (v.vx * s + v.vy * c) * dt
        clearance, hit = self._world.clearance(nx, ny)
        if clearance < p.body_radius_m:
            self._velocity = Twist2D()
            self._command = Twist2D()
            self._faults.append(f"collision:{hit}")
            self._mode = Mode.FAULT
        else:
            self._odometer += math.hypot(nx - pose.x, ny - pose.y)
            self._pose = Pose2D(nx, ny, _wrap(pose.yaw + v.wz * dt))

        speed = math.hypot(v.vx, v.vy) + 0.3 * abs(v.wz)
        if self._mode in (Mode.STANDING, Mode.WALKING):
            self._mode = Mode.WALKING if speed > 0.02 else Mode.STANDING
        self._gait_amplitude = _approach(
            self._gait_amplitude,
            min(1.0, speed / 0.6) if self._mode is Mode.WALKING else 0.0,
            4.0 * dt,
        )
        self._phase = (self._phase + 2 * math.pi * p.gait_hz * dt) % (2 * math.pi)

        drain = p.drain_lying_pct_s if self._posture == 0.0 else p.drain_standing_pct_s
        drain += p.drain_per_mps_pct_s * speed
        self._battery = max(0.0, self._battery - drain * dt)

    def _advance_posture(self, dt: float) -> None:
        rate = dt / self.params.posture_duration_s
        if self._mode is Mode.STANDING_UP:
            self._posture = min(1.0, self._posture + rate)
            if self._posture >= 1.0:
                self._mode = Mode.STANDING
        elif self._mode is Mode.LYING_DOWN:
            self._posture = max(0.0, self._posture - rate)
            if self._posture <= 0.0:
                self._mode = Mode.LYING

    def _joints(self) -> tuple[float, ...]:
        angles = []
        k = self._posture
        for name in JOINT_NAMES:
            leg, joint = name.split("_")[0], name.split("_")[1]
            base = _LIE_JOINTS[joint] + k * (_STAND_JOINTS[joint] - _LIE_JOINTS[joint])
            if joint == "hip" and leg in ("FL", "RL"):
                base = -base
            if joint == "thigh" and leg in ("RR", "RL"):
                base += 0.2 * k
            swing = math.sin(self._phase + _TROT_OFFSET[leg])
            amp = self._gait_amplitude
            if joint == "thigh":
                base += 0.3 * amp * swing
            elif joint == "calf":
                base -= 0.45 * amp * max(0.0, swing)
            angles.append(round(base, 6))
        return tuple(angles)

    def _health(self) -> SimHealth:
        if self._faults:
            return SimHealth.FAULTED
        if self._battery < self.params.degraded_battery_pct:
            return SimHealth.DEGRADED
        return SimHealth.HEALTHY

    def _capture(self) -> SimState:
        self._sequence += 1
        p = self.params
        clearance, nearest = self._world.clearance(self._pose.x, self._pose.y)
        return SimState(
            backend=self.name,
            sim_time=self._t,
            observed_at=self._t,
            sequence=self._sequence,
            pose=self._pose,
            body_height_m=p.lie_height_m
            + self._posture * (p.stand_height_m - p.lie_height_m),
            velocity=self._velocity,
            command=self._command,
            joints=self._joints(),
            battery_percent=round(self._battery, 4),
            mode=self._mode,
            health=self._health(),
            faults=tuple(self._faults),
            extras={
                "clearance_m": round(clearance - p.body_radius_m, 4),
                "nearest": nearest,
                "odometer_m": round(self._odometer, 4),
                "gait_phase": round(self._phase, 4),
            },
        )
