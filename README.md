# robot-dog-sim

A small, deterministic CPU kinematic simulator for exercising quadruped-motion ideas in software.

![CI](https://github.com/couplet-physical-ai/robot-dog-sim/actions/workflows/ci.yml/badge.svg) ![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)

Created at [Exowatt](https://exowatt.com).

**Scope:** this fresh export contains only an in-process kinematic model and synthetic arena geometry. It includes no hardware drivers, robot SDKs, safety controller, network bridge, deployment, real-world data, photos, pretrained weights, or vendor model assets. Commands affect only the in-memory simulation; nothing in this package can connect to or control a physical robot. Its simplified motion is not a physics model or a safety qualification.

## Quick start

Requires Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```console
uv sync
uv run pytest -q
```

```python
from robot_dog_sim.sim import KinematicGo2, Mode, empty_world

sim = KinematicGo2(empty_world())
sim.stand_up()
sim.step(1.5)
assert sim.snapshot().mode is Mode.STANDING
sim.set_velocity(0.3, 0.0, 0.0)
state = sim.step(0.1)
print(state.pose)
```

The model has deterministic acceleration limits, a command timeout, simple arena collisions, and simulated posture and battery state. All coordinates, model behavior, and observations are synthetic.

The test suite includes repeatable open-floor motion, obstacle-contact and recovery, command timeout, and telemetry-freshness scenarios. These exercise software behavior only; they do not model actuator physics or establish real-robot safety.

## Optional `robot-dog` telemetry integration

The optional `robot-dog` extra pins the separately published [`couplet-physical-ai/robot-dog`](https://github.com/couplet-physical-ai/robot-dog) API at a public commit. Its `TelemetryReader`/`RobotTelemetry` contract can consume simulator observations:

```console
uv sync --extra robot-dog
```

```python
from robot_dog_sim.adapters.robot_dog import SimulationTelemetryReader
from robot_dog_sim.sim import KinematicGo2, empty_world

sim = KinematicGo2(empty_world())
telemetry = SimulationTelemetryReader(sim).read_telemetry()
```

This adapter supplies read-only telemetry only. It does not expose a robot command writer, open a connection, or forward simulator commands to hardware. The base install has no `robot-dog` dependency; compatibility tests are skipped unless the optional extra is installed.

## Configuration

Pass a `World` and `Go2KinematicParams` to `KinematicGo2` to change arena geometry or model parameters. `empty_world()` and `lab_world()` are synthetic examples. The implementation is self-contained; it has no hardware, network, simulator-service, or credential configuration.

## License and contributing

Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE). Contributions must be DCO-signed (`git commit -s`); see [CONTRIBUTING.md](CONTRIBUTING.md). Report security issues through [private vulnerability reporting](https://github.com/couplet-physical-ai/robot-dog-sim/security/advisories/new).
