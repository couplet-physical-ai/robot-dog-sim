from __future__ import annotations

import math

import pytest

from robot_dog_sim.sim import (
    JOINT_NAMES,
    BoxObstacle,
    CircleObstacle,
    KinematicGo2,
    Mode,
    SimHealth,
    World,
)


def stand(robot: KinematicGo2) -> None:
    robot.stand_up()
    robot.step(1.5)
    assert robot.snapshot().mode is Mode.STANDING


def drive(robot: KinematicGo2, seconds: float, vx=0.0, vy=0.0, wz=0.0, dt=0.02):
    for _ in range(round(seconds / dt)):
        robot.set_velocity(vx, vy, wz)
        robot.step(dt)
    return robot.snapshot()


def test_starts_lying_and_ignores_velocity(robot):
    state = drive(robot, 1.0, vx=1.0)
    assert state.mode is Mode.LYING
    assert state.pose.x == 0.0
    assert len(state.joints) == len(JOINT_NAMES) == 12


def test_stand_up_raises_body(robot):
    lying = robot.snapshot().body_height_m
    robot.stand_up()
    robot.step(0.6)
    assert robot.snapshot().mode is Mode.STANDING_UP
    robot.step(1.0)
    state = robot.snapshot()
    assert state.mode is Mode.STANDING
    assert state.body_height_m > lying


def test_velocity_tracks_with_acceleration_limit(robot):
    stand(robot)
    state = drive(robot, 0.1, vx=1.0)
    assert state.velocity.vx == pytest.approx(0.2, abs=1e-6)
    state = drive(robot, 1.0, vx=1.0)
    assert state.velocity.vx == pytest.approx(1.0)
    assert state.mode is Mode.WALKING
    assert state.pose.x > 0.5


def test_command_is_clamped_to_robot_envelope(robot):
    stand(robot)
    state = drive(robot, 2.0, vx=9.0, wz=-9.0)
    assert state.command.vx == robot.params.max_forward_mps
    assert state.command.wz == -robot.params.max_yaw_rad_s


def test_command_watchdog_decays_to_zero(robot):
    stand(robot)
    drive(robot, 1.0, vx=1.0)
    robot.step(0.4)
    assert robot.snapshot().velocity.vx == pytest.approx(1.0)
    robot.step(0.7)
    state = robot.snapshot()
    assert state.velocity.vx == 0.0
    assert state.mode is Mode.STANDING


def test_yaw_integrates_in_world_frame(robot):
    stand(robot)
    drive(robot, 1.0, wz=math.pi / 2)
    state = drive(robot, 2.0, vx=0.5)
    assert state.pose.yaw > 1.0
    assert state.pose.y > state.pose.x


def test_collision_latches_fault_and_recover_clears_it():
    robot = KinematicGo2(World(obstacles=(CircleObstacle(1.0, 0.0, 0.2, "post"),)))
    stand(robot)
    state = drive(robot, 3.0, vx=0.5)
    assert state.mode is Mode.FAULT
    assert state.health is SimHealth.FAULTED
    assert state.faults == ("collision:post",)
    assert state.pose.x < 1.0 - 0.2 - robot.params.body_radius_m + 0.02
    assert drive(robot, 0.5, vx=0.5).pose == state.pose
    robot.recover()
    assert robot.snapshot().health is SimHealth.HEALTHY
    assert robot.snapshot().mode is Mode.STANDING


def test_frozen_telemetry_keeps_old_sample(robot):
    stand(robot)
    before = robot.snapshot()
    robot.freeze_telemetry(True)
    robot.step(2.0)
    assert robot.snapshot().sequence == before.sequence
    assert robot.snapshot().telemetry_frozen
    assert robot.ground_truth().sim_time > before.sim_time
    robot.freeze_telemetry(False)
    assert robot.snapshot().observed_at == robot.sim_time


def test_battery_drains_and_degrades(robot):
    start = robot.snapshot().battery_percent
    stand(robot)
    drive(robot, 5.0, vx=1.0)
    assert robot.snapshot().battery_percent < start
    robot.set_battery(5.0)
    assert robot.snapshot().health is SimHealth.DEGRADED
    with pytest.raises(ValueError):
        robot.set_battery(120.0)


def test_stand_down_stops_and_lies(robot):
    stand(robot)
    drive(robot, 1.0, vx=1.0)
    robot.stand_down()
    robot.step(2.0)
    state = robot.snapshot()
    assert state.mode is Mode.LYING
    assert state.velocity.vx == 0.0


def test_deterministic(robot):
    other = KinematicGo2(robot.world)
    for r in (robot, other):
        stand(r)
        drive(r, 2.0, vx=0.7, vy=0.1, wz=0.3)
    assert robot.snapshot() == other.snapshot()


def test_rejects_bad_inputs(robot):
    with pytest.raises(ValueError):
        robot.step(-1.0)
    with pytest.raises(ValueError):
        robot.set_velocity(float("nan"), 0.0, 0.0)


def test_reset_restores_spawn(robot):
    stand(robot)
    drive(robot, 1.0, vx=1.0)
    robot.reset()
    state = robot.snapshot()
    assert state.pose.x == 0.0 and state.sim_time == 0.0 and state.mode is Mode.LYING


def test_world_clearance():
    box = BoxObstacle(0.0, 0.0, 2.0, 1.0)
    assert box.clearance(2.0, 0.0) == pytest.approx(1.0)
    assert box.clearance(0.0, 0.0) == pytest.approx(-0.5)
    world = World(width_m=4.0, depth_m=4.0, obstacles=(box,))
    assert world.clearance(1.5, 1.8)[1] == "wall"
    assert world.to_dict()["obstacles"][0]["kind"] == "box"


def test_state_to_dict_names_joints(robot):
    data = robot.snapshot().to_dict()
    assert set(data["joints"]) == set(JOINT_NAMES)
    assert data["mode"] == "lying"
