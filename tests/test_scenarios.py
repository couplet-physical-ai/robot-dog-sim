from __future__ import annotations

from robot_dog_sim.sim import KinematicGo2, Mode, empty_world
from robot_dog_sim.sim.world import CircleObstacle, World


def _open_floor_trace() -> tuple[float, float, str]:
    robot = KinematicGo2(empty_world())
    robot.stand_up()
    robot.step(1.2)
    for _ in range(5):
        robot.set_velocity(0.6, 0.0, 0.0)
        state = robot.step(0.2)
    robot.stop()
    settled = robot.step(1.0)
    return state.pose.x, settled.velocity.vx, settled.mode.value


def test_open_floor_replay_is_repeatable_and_stops_cleanly():
    first = _open_floor_trace()
    assert first == _open_floor_trace()
    x, speed, mode = first
    assert x > 0.2
    assert abs(speed) < 0.02
    assert mode == Mode.STANDING.value


def test_synthetic_obstacle_contact_latches_and_recovers():
    world = World(
        width_m=8.0,
        depth_m=4.0,
        spawn=(-1.0, 0.0, 0.0),
        obstacles=(CircleObstacle(0.5, 0.0, 0.25, "test-barrier"),),
        name="synthetic-contact-test",
    )
    robot = KinematicGo2(world, start_standing=True)

    for _ in range(30):
        robot.set_velocity(1.0, 0.0, 0.0)
        state = robot.step(0.1)
        if state.mode is Mode.FAULT:
            break

    assert state.mode is Mode.FAULT
    assert any(fault == "collision:test-barrier" for fault in state.faults)
    robot.recover()
    assert robot.snapshot().mode is Mode.STANDING


def test_command_watchdog_is_a_repeatable_synthetic_scenario():
    robot = KinematicGo2(empty_world(), start_standing=True)
    robot.set_velocity(0.8, 0.0, 0.0)
    moving = robot.step(0.2)
    assert moving.velocity.vx > 0.0

    timed_out = robot.step(1.0)
    assert abs(timed_out.velocity.vx) < 0.02
    assert timed_out.pose.x > moving.pose.x
