"""A flat rectangular arena with static obstacles."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # Terrain is loaded lazily; NumPy is a core package dependency.
    from .terrain import SiteParams, Terrain


@dataclass(frozen=True)
class CircleObstacle:
    x: float
    y: float
    radius: float
    name: str = "pillar"

    def clearance(self, x: float, y: float) -> float:
        return math.hypot(x - self.x, y - self.y) - self.radius

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "circle",
            "name": self.name,
            "x": self.x,
            "y": self.y,
            "radius": self.radius,
        }


@dataclass(frozen=True)
class BoxObstacle:
    """An axis-aligned box given by its centre and full size."""

    x: float
    y: float
    width: float
    depth: float
    name: str = "crate"

    def clearance(self, x: float, y: float) -> float:
        dx = max(abs(x - self.x) - self.width / 2, 0.0)
        dy = max(abs(y - self.y) - self.depth / 2, 0.0)
        if dx == 0.0 and dy == 0.0:
            return -min(
                self.width / 2 - abs(x - self.x), self.depth / 2 - abs(y - self.y)
            )
        return math.hypot(dx, dy)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "box",
            "name": self.name,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "depth": self.depth,
        }


Obstacle = CircleObstacle | BoxObstacle


def _number(value: Any, key: str, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{key} must be a number")
    value = float(value)
    if not math.isfinite(value) or (positive and value <= 0.0):
        raise ValueError(f"{key} must be finite{' and positive' if positive else ''}")
    return value


def _finite(data: dict[str, Any], key: str, positive: bool = False) -> float:
    return _number(data.get(key), key, positive)


def _name(data: dict[str, Any], default: str) -> str:
    value = data.get("name", default)
    if not isinstance(value, str) or not 0 < len(value) <= 64:
        raise ValueError("name must be a string of 1..64 characters")
    return value


def obstacle_from_dict(data: dict[str, Any]) -> Obstacle:
    """Inverse of ``Obstacle.to_dict``; raises ``ValueError`` on bad input."""

    if not isinstance(data, dict):
        raise ValueError("obstacle must be an object")
    kind = data.get("kind")
    if kind == "circle":
        if set(data) - {"kind", "name", "x", "y", "radius"}:
            raise ValueError("unexpected circle obstacle fields")
        return CircleObstacle(
            _finite(data, "x"),
            _finite(data, "y"),
            _finite(data, "radius", positive=True),
            _name(data, "pillar"),
        )
    if kind == "box":
        if set(data) - {"kind", "name", "x", "y", "width", "depth"}:
            raise ValueError("unexpected box obstacle fields")
        return BoxObstacle(
            _finite(data, "x"),
            _finite(data, "y"),
            _finite(data, "width", positive=True),
            _finite(data, "depth", positive=True),
            _name(data, "crate"),
        )
    raise ValueError(f"unknown obstacle kind {kind!r}")


FLOOR_KINDS = ("ice", "step", "cable", "ramp", "stairs")
STAIR_TREAD_M = 0.3
# Tallest allowed ``height`` per kind: a ramp's peak, one stair's rise.
FLOOR_MAX_HEIGHT = {"ramp": 1.0, "stairs": 0.2}


@dataclass(frozen=True)
class FloorPatch:
    """Walkable floor that isn't flat or grippy: an icy patch, a low step, a
    cable lying across the floor (along ``depth``), a ramp or a stair flight.
    Ramps and stairs climb along +x to ``height`` (a ramp's peak, or each
    stair's rise, 0.3 m treads) at the middle and come back down.  Physics
    backends model them; the kinematic model walks over them as if flat."""

    kind: str
    x: float
    y: float
    width: float
    depth: float
    name: str = "patch"
    height: float = 0.0  # step height, cable diameter, ramp peak, stair rise

    @property
    def grade_deg(self) -> float:
        """A ramp's slope, or a stair flight's pitch."""

        if self.kind == "ramp":
            return math.degrees(math.atan2(self.height, self.width / 2))
        if self.kind == "stairs":
            return math.degrees(math.atan2(self.height, STAIR_TREAD_M))
        return 0.0

    @property
    def stairs(self) -> int:
        """Stairs up (and as many down) in a flight."""

        return max(1, int(self.width / 2 / STAIR_TREAD_M + 1e-9))

    def contains(self, x: float, y: float) -> bool:
        return abs(x - self.x) <= self.width / 2 and abs(y - self.y) <= self.depth / 2

    def distance(self, x: float, y: float) -> float:
        """From a point to the patch (0 inside it)."""

        dx = max(abs(x - self.x) - self.width / 2, 0.0)
        dy = max(abs(y - self.y) - self.depth / 2, 0.0)
        return math.hypot(dx, dy)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "depth": self.depth,
            "height": self.height,
        }


def floor_from_dict(data: dict[str, Any]) -> FloorPatch:
    if not isinstance(data, dict) or data.get("kind") not in FLOOR_KINDS:
        raise ValueError(f"floor kind must be one of {', '.join(FLOOR_KINDS)}")
    height = _number(data.get("height", 0.0), "height")
    limit = FLOOR_MAX_HEIGHT.get(data["kind"], 0.15)
    if not 0.0 <= height <= limit:
        raise ValueError(f"{data['kind']} height must be 0-{limit:g} m")
    return FloorPatch(
        kind=data["kind"],
        x=_finite(data, "x"),
        y=_finite(data, "y"),
        width=_finite(data, "width", positive=True),
        depth=_finite(data, "depth", positive=True),
        name=_name(data, "patch"),
        height=height,
    )


WALL_NAMES = ("wall-north", "wall-south", "wall-east", "wall-west")


@dataclass(frozen=True)
class World:
    """Arena centred on the origin; the robot spawns at ``spawn``."""

    width_m: float = 12.0
    depth_m: float = 8.0
    obstacles: tuple[Obstacle, ...] = field(default_factory=tuple)
    spawn: tuple[float, float, float] = (0.0, 0.0, 0.0)
    name: str = "lab"
    floor: tuple[FloorPatch, ...] = field(default_factory=tuple)
    # Outdoor ground (a height field); None is the flat lab floor.
    terrain: Terrain | None = None

    @property
    def uneven(self) -> bool:
        """Whether the ground anywhere is not the flat z = 0 floor."""

        return bool(self.floor) or self.terrain is not None

    def __post_init__(self) -> None:
        # Names are later used as simulator object names, so duplicates and wall-name clashes are rejected before a backend sees them.
        for kind, names in (
            ("obstacle", [o.name for o in self.obstacles]),
            ("floor feature", [f.name for f in self.floor]),
        ):
            seen: set[str] = set()
            for name in names:
                if name in seen:
                    raise ValueError(f"two {kind}s are named {name!r}")
                seen.add(name)
        clash = {o.name for o in self.obstacles} & set(WALL_NAMES)
        if clash:
            raise ValueError(f"{sorted(clash)[0]!r} is the name of an arena wall")

    def ground_height(self, x: float, y: float) -> float:
        """Height of the walkable floor at a point: ramps, stairs and steps
        raise it; ice and cables don't count."""

        top = self.terrain.height(x, y) if self.terrain is not None else 0.0
        for f in self.floor:
            if not f.contains(x, y):
                continue
            if f.kind == "step":
                top = max(top, f.height)
            elif f.kind == "ramp":
                top = max(top, f.height * (1 - abs(x - f.x) / (f.width / 2)))
            elif f.kind == "stairs":
                from_edge = f.width / 2 - abs(x - f.x)
                level = min(f.stairs, int(from_edge / STAIR_TREAD_M + 1e-9) + 1)
                top = max(top, level * f.height)
        return top

    def floor_at(self, x: float, y: float) -> FloorPatch | None:
        return next((f for f in self.floor if f.contains(x, y)), None)

    def with_obstacle_moved(self, name: str, x: float, y: float) -> World:
        """A copy with obstacle ``name`` centred at ``(x, y)`` (inside the walls)."""

        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("position must be finite")
        if abs(x) > self.width_m / 2 or abs(y) > self.depth_m / 2:
            raise ValueError("position is outside the arena")
        if not any(o.name == name for o in self.obstacles):
            raise ValueError(f"no obstacle named {name!r}")
        return replace(
            self,
            obstacles=tuple(
                replace(o, x=x, y=y) if o.name == name else o for o in self.obstacles
            ),
        )

    def wall_clearance(self, x: float, y: float) -> float:
        return min(self.width_m / 2 - abs(x), self.depth_m / 2 - abs(y))

    def clearance(self, x: float, y: float) -> tuple[float, str]:
        """Smallest distance from a point to any wall or obstacle, and its name."""

        best, name = self.wall_clearance(x, y), "wall"
        for obstacle in self.obstacles:
            distance = obstacle.clearance(x, y)
            if distance < best:
                best, name = distance, obstacle.name
        return best, name

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "width_m": self.width_m,
            "depth_m": self.depth_m,
            "spawn": list(self.spawn),
            "obstacles": [obstacle.to_dict() for obstacle in self.obstacles],
            "floor": [patch.to_dict() for patch in self.floor],
            **({"terrain": self.terrain.to_dict()} if self.terrain else {}),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], max_obstacles: int = 256) -> World:
        """Inverse of :meth:`to_dict`; raises ``ValueError`` on bad input."""

        if not isinstance(data, dict):
            raise ValueError("world must be an object")
        if set(data) - {"name", "width_m", "depth_m", "spawn", "obstacles", "floor"}:
            raise ValueError("unexpected world fields")
        spawn = data.get("spawn", [0.0, 0.0, 0.0])
        if not isinstance(spawn, list | tuple) or len(spawn) != 3:
            raise ValueError("spawn must be [x, y, yaw]")
        x, y, yaw = (_number(v, "spawn") for v in spawn)
        obstacles = data.get("obstacles", [])
        if not isinstance(obstacles, list | tuple) or len(obstacles) > max_obstacles:
            raise ValueError(f"obstacles must be a list of at most {max_obstacles}")
        floor = data.get("floor", [])
        if not isinstance(floor, list | tuple) or len(floor) > max_obstacles:
            raise ValueError(f"floor must be a list of at most {max_obstacles}")
        return cls(
            width_m=_finite(data, "width_m", positive=True),
            depth_m=_finite(data, "depth_m", positive=True),
            obstacles=tuple(obstacle_from_dict(o) for o in obstacles),
            spawn=(x, y, yaw),
            name=_name(data, "lab"),
            floor=tuple(floor_from_dict(f) for f in floor),
        )


def lab_world() -> World:
    """The default lab: an open floor with a few things to walk around."""

    return World(
        name="lab",
        obstacles=(
            CircleObstacle(3.0, 1.5, 0.3, "pillar-a"),
            CircleObstacle(-3.5, -2.0, 0.3, "pillar-b"),
            BoxObstacle(2.5, -2.2, 1.2, 0.8, "crate"),
            BoxObstacle(-2.0, 2.4, 0.6, 1.6, "bench"),
        ),
    )


def course_world() -> World:
    """A long corridor with an icy patch, a cable and a low step to cross."""

    return World(
        name="course",
        width_m=20.0,
        depth_m=6.0,
        spawn=(-8.0, 0.0, 0.0),
        floor=(
            FloorPatch("ice", -4.5, 0.0, 2.0, 3.0, "ice"),
            FloorPatch("cable", 0.0, 0.0, 0.03, 4.0, "cable", height=0.03),
            FloorPatch("step", 4.5, 0.0, 1.0, 3.0, "step", height=0.06),
        ),
    )


def hills_world() -> World:
    """A corridor of ramps getting steeper and stair flights getting taller."""

    floor = []
    for i, deg in enumerate((5, 10, 15, 20)):
        peak = round(1.0 * math.tan(math.radians(deg)), 3)
        floor.append(
            FloorPatch("ramp", -9.0 + 4.0 * i, 1.6, 2.0, 1.6, f"ramp {deg}°", peak)
        )
    for i, rise in enumerate((0.04, 0.07, 0.10, 0.13)):
        floor.append(
            FloorPatch(
                "stairs",
                -9.0 + 4.0 * i,
                -1.6,
                1.8,
                1.6,
                f"stairs {round(rise * 100)} cm",
                rise,
            )
        )
    return World(
        name="hills",
        width_m=24.0,
        depth_m=6.0,
        spawn=(-11.0, 1.6, 0.0),
        floor=tuple(floor),
    )


def site_world(
    seed: int = 7,
    width_m: float = 24.0,
    depth_m: float = 16.0,
    params: SiteParams | None = None,
) -> World:
    """Synthetic outdoor test terrain (see :func:`site_terrain`): 24 x
    16 m of graded, uneven ground with a swale, a mound, a pothole, rocks
    and grass.  Synthetic, not a surveyed site.  Uses the package NumPy dependency."""

    from .terrain import site_terrain

    return World(
        name="site",
        width_m=width_m,
        depth_m=depth_m,
        spawn=(-width_m / 2 + 2.0, -depth_m / 2 + 2.0, 0.0),
        terrain=site_terrain(width_m, depth_m, seed=seed, params=params),
    )


def empty_world() -> World:
    return World(name="empty", width_m=20.0, depth_m=20.0)


WORLDS = {
    "lab": lab_world,
    "empty": empty_world,
    "course": course_world,
    "hills": hills_world,
    "site": site_world,
}
