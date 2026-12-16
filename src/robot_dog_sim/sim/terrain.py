"""Outdoor ground for deployment-site surveys: a height field, the features
planted in it (so a survey can be scored against the truth), and ground
cover a LiDAR sees but a foot pushes through.

The generated site is synthetic.  Its sizes (a 1-2 % graded pad, a drainage
swale, a spoil mound, a pothole, loose rocks, a patch of grass) are chosen to
be typical of an unfinished pad, not based on any real-site survey.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

FEATURE_KINDS = ("mound", "swale", "pothole", "rock")


@dataclass(frozen=True)
class TerrainFeature:
    """Something planted in the ground: a mound or rock (up) or a swale or
    pothole (down).  ``height`` is signed (m, relative to the graded pad);
    a swale runs along y over the whole site at ``x``."""

    kind: str
    x: float
    y: float
    height: float
    radius: float

    @property
    def is_high(self) -> bool:
        return self.height > 0


@dataclass(frozen=True)
class GroundCover:
    """Grass or brush: LiDAR returns come off its top (``height`` above the
    ground), the feet stand on the ground beneath it."""

    x: float
    y: float
    width: float
    depth: float
    height: float
    name: str = "grass"

    def contains(self, x: float, y: float) -> bool:
        return abs(x - self.x) <= self.width / 2 and abs(y - self.y) <= self.depth / 2


@dataclass(frozen=True, eq=False)
class Terrain:
    """A height field on a regular grid.

    ``heights[j, i]`` is the ground at ``x = x0 + i * resolution``,
    ``y = y0 + j * resolution`` (rows along y, as synthetic heightfield layout).  Heights
    between grid points are bilinear; outside the grid they are clamped to
    the edge."""

    heights: np.ndarray
    resolution: float
    x0: float
    y0: float
    features: tuple[TerrainFeature, ...] = ()
    cover: tuple[GroundCover, ...] = ()
    grade: tuple[float, float] = (0.0, 0.0)  # designed slope dz/dx, dz/dy
    pad: tuple[float, float, float, float] | None = None  # x, y, w, d graded flat
    name: str = "terrain"
    _xs: np.ndarray = field(init=False, repr=False)
    _ys: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        ny, nx = self.heights.shape
        object.__setattr__(self, "_xs", self.x0 + self.resolution * np.arange(nx))
        object.__setattr__(self, "_ys", self.y0 + self.resolution * np.arange(ny))

    @property
    def xs(self) -> np.ndarray:
        return self._xs

    @property
    def ys(self) -> np.ndarray:
        return self._ys

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """(x min, x max, y min, y max) of the grid."""

        return (
            float(self._xs[0]),
            float(self._xs[-1]),
            float(self._ys[0]),
            float(self._ys[-1]),
        )

    def height(self, x: float, y: float) -> float:
        """Ground height (m) at a point, bilinear between grid points."""

        ny, nx = self.heights.shape
        fx = min(max((x - self.x0) / self.resolution, 0.0), nx - 1.000001)
        fy = min(max((y - self.y0) / self.resolution, 0.0), ny - 1.000001)
        i, j = int(fx), int(fy)
        tx, ty = fx - i, fy - j
        h = self.heights
        return float(
            (1 - ty) * ((1 - tx) * h[j, i] + tx * h[j, i + 1])
            + ty * ((1 - tx) * h[j + 1, i] + tx * h[j + 1, i + 1])
        )

    def heights_at(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Vectorised :meth:`height` for arrays of points."""

        ny, nx = self.heights.shape
        fx = np.clip((np.asarray(xs) - self.x0) / self.resolution, 0, nx - 1.000001)
        fy = np.clip((np.asarray(ys) - self.y0) / self.resolution, 0, ny - 1.000001)
        i, j = fx.astype(int), fy.astype(int)
        tx, ty = fx - i, fy - j
        h = self.heights
        return (1 - ty) * ((1 - tx) * h[j, i] + tx * h[j, i + 1]) + ty * (
            (1 - tx) * h[j + 1, i] + tx * h[j + 1, i + 1]
        )

    def to_dict(self) -> dict[str, object]:
        """A summary for the console and reports (not the full grid)."""

        lo, hi = float(self.heights.min()), float(self.heights.max())
        return {
            "name": self.name,
            "resolution_m": self.resolution,
            "extent": list(self.extent),
            "min_m": round(lo, 3),
            "max_m": round(hi, 3),
            "features": [f.__dict__ for f in self.features],
            "cover": [c.__dict__ for c in self.cover],
        }


def _bump(xx: np.ndarray, yy: np.ndarray, x: float, y: float, r: float) -> np.ndarray:
    """A smooth bump of height 1 and (Gaussian) radius ``r``."""

    return np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * (r / 2) ** 2))


@dataclass(frozen=True)
class SiteParams:
    """The sizes of what :func:`site_terrain` plants.  The defaults are the
    standard synthetic site; a parameter sweep varies them.  Heights in m,
    grades as dz/dx (0.015 = 1.5 %)."""

    grade_x: float = 0.015
    grade_y: float = 0.006
    wave_m: float = 0.004  # amplitude of each of the 6 long waves
    swale_m: float = 0.12
    mound_m: float = 0.15
    pothole_m: float = 0.08
    rocks: int = 3
    rock_m: tuple[float, float] = (0.04, 0.06)  # drawn uniformly
    grass_m: float = 0.08  # 0: no grass
    grass_size_m: tuple[float, float] = (3.0, 2.0)
    flat_pad: bool = True


def site_terrain(
    width_m: float = 24.0,
    depth_m: float = 16.0,
    seed: int = 7,
    resolution: float = 0.1,
    params: SiteParams | None = None,
) -> Terrain:
    """A synthetic, unfinished deployment pad: graded at ~1.5 % along x and
    ~0.6 % across, with a drainage swale, a spoil mound, a pothole, a few
    loose rocks, a patch of grass, a 4 x 3 m pad graded flat, and a
    centimetre of gentle unevenness everywhere.  Seeded, so it repeats.

    Slopes stay under ~10 deg so the walking policy can cross all of it."""

    sp = params or SiteParams()
    rng = np.random.default_rng(seed)
    hw, hd = width_m / 2, depth_m / 2
    xs = np.arange(-hw, hw + 1e-9, resolution)
    ys = np.arange(-hd, hd + 1e-9, resolution)
    xx, yy = np.meshgrid(xs, ys)
    gx = sp.grade_x * float(rng.choice([-1, 1]))
    gy = sp.grade_y * float(rng.choice([-1, 1]))
    z = gx * xx + gy * yy
    # Unevenness: a few long, low waves (about +-1 cm).
    for _ in range(6):
        kx, ky = rng.uniform(-1.2, 1.2, 2)
        z += sp.wave_m * np.sin(kx * xx + ky * yy + rng.uniform(0, 2 * math.pi))
    features: list[TerrainFeature] = []

    def free(x: float, y: float, r: float) -> bool:
        return all(math.hypot(x - f.x, y - f.y) > r + f.radius + 0.6 for f in features)

    def place(r: float, margin: float = 2.5) -> tuple[float, float]:
        for _ in range(200):
            x = float(rng.uniform(-hw + margin, hw - margin))
            y = float(rng.uniform(-hd + margin, hd - margin))
            if free(x, y, r):
                return x, y
        raise RuntimeError("no room left on the site")

    # A swale across the site (drainage), 12 cm deep, ~2 m wide.
    sx = float(rng.uniform(-hw * 0.5, -hw * 0.2))
    z -= sp.swale_m * np.exp(-((xx - sx) ** 2) / (2 * 0.5**2))
    features.append(TerrainFeature("swale", sx, 0.0, -sp.swale_m, 1.0))
    # A spoil mound, 15 cm, ~2.4 m across.
    mx, my = place(1.2)
    z += sp.mound_m * _bump(xx, yy, mx, my, 2.4)
    features.append(TerrainFeature("mound", mx, my, sp.mound_m, 1.2))
    # A pothole, 8 cm deep, ~0.9 m across.
    px, py = place(0.45)
    z -= sp.pothole_m * _bump(xx, yy, px, py, 0.9)
    features.append(TerrainFeature("pothole", px, py, -sp.pothole_m, 0.45))
    # Loose rocks, 4-6 cm, ~0.3 m across.
    for _ in range(sp.rocks):
        rx, ry = place(0.15)
        h = float(rng.uniform(*sp.rock_m))
        z += h * _bump(xx, yy, rx, ry, 0.3)
        features.append(TerrainFeature("rock", rx, ry, round(h, 3), 0.15))
    # A pad graded flat (to the design slope), blended over 0.5 m.
    cx, cy = place(2.5, margin=3.5)
    pw, pd = 4.0, 3.0
    design = gx * xx + gy * yy
    dx = np.clip((np.abs(xx - cx) - pw / 2) / 0.5, 0, 1)
    dy = np.clip((np.abs(yy - cy) - pd / 2) / 0.5, 0, 1)
    blend = np.maximum(dx, dy)
    if sp.flat_pad:
        z = blend * z + (1 - blend) * design
    # Grass: LiDAR sees its top, 8 cm up; the feet don't.
    gxc, gyc = place(1.5)
    for _ in range(200):  # and away from the flat pad
        if abs(gxc - cx) > pw / 2 + 2.0 or abs(gyc - cy) > pd / 2 + 2.0:
            break
        gxc, gyc = place(1.5)
    gw, gd = sp.grass_size_m
    cover = (GroundCover(gxc, gyc, gw, gd, sp.grass_m),) if sp.grass_m > 0 else ()
    return Terrain(
        heights=z.astype(float),
        resolution=resolution,
        x0=float(xs[0]),
        y0=float(ys[0]),
        features=tuple(features),
        cover=cover,
        grade=(gx, gy),
        pad=(cx, cy, pw, pd) if sp.flat_pad else None,
        name=f"site-{seed}",
    )
