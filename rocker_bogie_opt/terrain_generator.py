#!/usr/bin/env python3
"""
terrain_generator.py
====================
Generates randomised Gazebo heightmap terrain images + .world files.

Terrain parameters (all exposed as constructor args or CLI flags):
  --size          World XY footprint in metres            (default 4.0)
  --resolution    Heightmap image resolution in pixels    (default 257)
  --max_height    Absolute ceiling of any terrain point   (default 0.30 m)
  --max_step      Maximum allowable single step height    (default 0.10 m)
  --max_incline   Maximum slope anywhere on map [deg]     (default 25.0)
  --avg_incline   Target average slope across map [deg]   (default 10.0)
  --steps         Add discrete rectangular step features  (default False)
  --n_steps       Number of step features if enabled      (default 3)
  --seed          RNG seed for reproducibility            (default random)
  --out_dir       Output directory                        (default /tmp/terrain)
  --name          Base filename                           (default terrain)

Outputs:
  <out_dir>/<name>.png    — 16-bit grayscale heightmap (Gazebo format)
  <out_dir>/<name>.world  — complete Gazebo world file referencing the PNG

Usage:
  python3 terrain_generator.py --max_step 0.10 --max_incline 25 --steps
"""

import argparse
import os
import sys
import math
import random

import numpy as np
from PIL import Image   # pillow


# ---------------------------------------------------------------------------
# Noise helpers
# ---------------------------------------------------------------------------

def _fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6 - 15) + 10)


def _lerp(a, b, t):
    return a + t * (b - a)


def perlin2d(shape: tuple, scale: float = 0.1, octaves: int = 6,
             persistence: float = 0.5, lacunarity: float = 2.0,
             seed: int = 0) -> np.ndarray:
    """Return a 2-D Perlin-noise array in [0, 1]."""
    rng = np.random.default_rng(seed)
    h, w = shape
    noise = np.zeros((h, w), dtype=np.float64)
    amplitude = 1.0
    frequency = scale
    max_val = 0.0

    for _ in range(octaves):
        # Grid for this octave
        gx = np.linspace(0, w * frequency, w, endpoint=False)
        gy = np.linspace(0, h * frequency, h, endpoint=False)
        xi = gx.astype(int)
        yi = gy.astype(int)[:, None]
        xf = gx - xi
        yf = (gy - gy.astype(int))[:, None]

        # Random gradient table
        table_size = 256
        perm = rng.permutation(table_size).astype(int)
        perm = np.tile(perm, 2)

        def grad(h_idx, x, y):
            h_mod = perm[h_idx % table_size] % 4
            gx_ = np.where((h_mod & 1) == 0, x, -x)
            gy_ = np.where((h_mod & 2) == 0, y, -y)
            return gx_ + gy_

        n00 = grad(perm[(xi   + perm[yi   % table_size]) % table_size], xf,   yf  )
        n10 = grad(perm[(xi+1 + perm[yi   % table_size]) % table_size], xf-1, yf  )
        n01 = grad(perm[(xi   + perm[(yi+1) % table_size]) % table_size], xf,   yf-1)
        n11 = grad(perm[(xi+1 + perm[(yi+1) % table_size]) % table_size], xf-1, yf-1)

        u = _fade(xf)
        v = _fade(yf)
        octave_noise = _lerp(_lerp(n00, n10, u), _lerp(n01, n11, u), v)

        noise += amplitude * octave_noise
        max_val += amplitude
        amplitude *= persistence
        frequency *= lacunarity

    noise = (noise / max_val + 1.0) / 2.0          # normalise to [0,1]
    return np.clip(noise, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Step-feature overlay
# ---------------------------------------------------------------------------

def add_steps(heightmap: np.ndarray, n_steps: int,
              max_step_norm: float, rng: random.Random) -> np.ndarray:
    """
    Stamp n_steps rectangular platforms with SHARP/INSTANT edges onto the
    heightmap.  The step height is SET (not added) to a fixed value so the
    transition from surrounding terrain is a hard vertical wall, exactly as
    a real stair-step would be.

    max_step_norm  — max step height as a fraction of max_height [0,1].
    Each platform height is drawn uniformly in
        [max_step_norm * 0.4,  max_step_norm]
    so steps vary in height but never exceed the configured limit.
    """
    h, w = heightmap.shape
    hmap = heightmap.copy()
    for _ in range(n_steps):
        # Random rectangle: 8–25 % of map width/height
        rw = int(rng.uniform(0.08, 0.25) * w)
        rh = int(rng.uniform(0.08, 0.25) * h)
        x0 = rng.randint(0, w - rw)
        y0 = rng.randint(0, h - rh)

        # Compute a flat target height = local terrain mean + step rise.
        # Using the local mean keeps the step grounded in its surroundings.
        local_mean = float(hmap[y0:y0+rh, x0:x0+rw].mean())
        step_rise  = rng.uniform(max_step_norm * 0.4, max_step_norm)
        target     = np.clip(local_mean + step_rise, 0.0, 1.0)

        # Hard-set every pixel in the rectangle to the same flat height
        # → instant vertical edge, zero slope on top
        hmap[y0:y0+rh, x0:x0+rw] = target

    return hmap


# ---------------------------------------------------------------------------
# Slope enforcement
# ---------------------------------------------------------------------------

def enforce_slope(heightmap: np.ndarray, pixel_size: float,
                  max_height: float, max_incline_deg: float,
                  avg_incline_deg: float) -> np.ndarray:
    """
    Iteratively clamp the heightmap so that:
      1. No local slope exceeds max_incline_deg.
      2. Average slope is nudged towards avg_incline_deg by global rescaling.
    """
    hmap = heightmap.copy()
    max_dz = pixel_size * math.tan(math.radians(max_incline_deg))
    max_dz_norm = max_dz / max_height   # in normalised [0,1] space

    # --- clamp max slope (simple iterative erosion) ---
    for _ in range(5):
        for dy, dx in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            shifted = np.roll(hmap, (dy, dx), axis=(0, 1))
            diff = hmap - shifted
            excess = np.maximum(diff - max_dz_norm, 0)
            hmap -= excess * 0.5

    # --- rescale to hit avg_incline target ---
    gy, gx = np.gradient(hmap)
    pixel_slope_rad = np.arctan(np.sqrt(gx**2 + gy**2) / pixel_size * max_height)
    current_avg = np.degrees(np.mean(pixel_slope_rad))
    if current_avg > 1e-3:
        scale = avg_incline_deg / current_avg
        # Rescale around mean so we don't just raise/lower everything
        mean_h = hmap.mean()
        hmap = mean_h + (hmap - mean_h) * scale
        hmap = np.clip(hmap, 0.0, 1.0)

    return hmap


# ---------------------------------------------------------------------------
# Gazebo .world template
# ---------------------------------------------------------------------------

WORLD_TEMPLATE = """\
<?xml version="1.0" ?>
<sdf version="1.6">
  <world name="{name}">

    <!-- Lighting -->
    <include>
      <uri>model://sun</uri>
    </include>

    <!-- Physics -->
    <physics name="default_physics" type="ode">
      <real_time_update_rate>1000</real_time_update_rate>
      <max_step_size>0.001</max_step_size>
    </physics>

    <!-- Heightmap terrain -->
    <model name="terrain">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry>
            <heightmap>
              <uri>file://{heightmap_path}</uri>
              <size>{size} {size} {max_height}</size>
              <pos>0 0 0</pos>
            </heightmap>
          </geometry>
          <surface>
            <friction>
              <ode>
                <mu>0.8</mu>
                <mu2>0.8</mu2>
              </ode>
            </friction>
          </surface>
        </collision>
        <visual name="visual">
          <geometry>
            <heightmap>
              <uri>file://{heightmap_path}</uri>
              <size>{size} {size} {max_height}</size>
              <pos>0 0 0</pos>
              <texture>
                <diffuse>file://media/materials/textures/dirt_diffuse.png</diffuse>
                <normal>file://media/materials/textures/flat_normal.png</normal>
                <size>1</size>
              </texture>
            </heightmap>
          </geometry>
        </visual>
      </link>
    </model>

    <!--
      Terrain parameters (for reference):
        World size      : {size} m
        Max height      : {max_height} m
        Max step        : {max_step} m
        Max incline     : {max_incline} deg
        Avg incline     : {avg_incline} deg
        Steps enabled   : {steps}
        RNG seed        : {seed}
    -->

  </world>
</sdf>
"""


# ---------------------------------------------------------------------------
# Main generator class
# ---------------------------------------------------------------------------

class TerrainGenerator:
    def __init__(
        self,
        size: float = 4.0,
        resolution: int = 257,
        max_height: float = 0.30,
        max_step: float = 0.10,
        max_incline: float = 25.0,
        avg_incline: float = 10.0,
        steps: bool = False,
        n_steps: int = 3,
        seed: int | None = None,
        out_dir: str = "/tmp/terrain",
        name: str = "terrain",
    ):
        self.size = size
        self.resolution = resolution
        self.max_height = max_height
        self.max_step = max_step
        self.max_incline = max_incline
        self.avg_incline = avg_incline
        self.steps = steps
        self.n_steps = n_steps
        self.seed = seed if seed is not None else random.randint(0, 2**31)
        self.out_dir = out_dir
        self.name = name

        os.makedirs(out_dir, exist_ok=True)

    # ------------------------------------------------------------------
    def generate(self) -> tuple[str, str]:
        """Generate heightmap PNG + world file. Returns (png_path, world_path)."""
        rng_py = random.Random(self.seed)
        pixel_size = self.size / self.resolution

        # 1. Base Perlin noise
        hmap = perlin2d(
            shape=(self.resolution, self.resolution),
            scale=0.04,
            octaves=7,
            persistence=0.55,
            lacunarity=2.0,
            seed=self.seed,
        )

        # 2. Optional step features
        if self.steps:
            max_step_norm = self.max_step / self.max_height
            hmap = add_steps(hmap, self.n_steps, max_step_norm, rng_py)

        # 3. Enforce slope constraints
        hmap = enforce_slope(
            hmap, pixel_size, self.max_height,
            self.max_incline, self.avg_incline
        )

        # 4. Clamp step height: no pixel may exceed max_step above its
        #    lowest 4-neighbour (local constraint)
        max_step_norm = self.max_step / self.max_height
        for dy, dx in [(0,1),(1,0),(0,-1),(-1,0)]:
            neighbour = np.roll(hmap, (dy, dx), axis=(0,1))
            diff = hmap - neighbour
            excess = np.maximum(diff - max_step_norm, 0)
            hmap -= excess

        hmap = np.clip(hmap, 0.0, 1.0)

        # 5. Save 16-bit PNG (Gazebo expects 16-bit grayscale heightmaps)
        img_array = (hmap * 65535).astype(np.uint16)
        png_path = os.path.join(self.out_dir, f"{self.name}.png")
        Image.fromarray(img_array, mode="I;16").save(png_path)

        # 6. Write .world file
        world_path = os.path.join(self.out_dir, f"{self.name}.world")
        with open(world_path, "w") as f:
            f.write(WORLD_TEMPLATE.format(
                name=self.name,
                heightmap_path=os.path.abspath(png_path),
                size=self.size,
                max_height=self.max_height,
                max_step=self.max_step,
                max_incline=self.max_incline,
                avg_incline=self.avg_incline,
                steps=self.steps,
                seed=self.seed,
            ))

        # 7. Print stats
        gy, gx = np.gradient(hmap)
        slopes_deg = np.degrees(np.arctan(
            np.sqrt(gx**2 + gy**2) / pixel_size * self.max_height))
        print(f"[terrain] Seed         : {self.seed}")
        print(f"[terrain] PNG          : {png_path}")
        print(f"[terrain] World        : {world_path}")
        print(f"[terrain] Height range : {hmap.min()*self.max_height:.3f} m"
              f" – {hmap.max()*self.max_height:.3f} m")
        print(f"[terrain] Slope  avg   : {slopes_deg.mean():.1f} deg  "
              f"(target {self.avg_incline} deg)")
        print(f"[terrain] Slope  max   : {slopes_deg.max():.1f} deg  "
              f"(limit  {self.max_incline} deg)")

        return png_path, world_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Generate parametric Gazebo terrain heightmaps")
    p.add_argument("--size",        type=float, default=4.0,
                   help="World XY size in metres (default 4.0)")
    p.add_argument("--resolution",  type=int,   default=257,
                   help="Heightmap resolution in pixels (must be 2^n+1, default 257)")
    p.add_argument("--max_height",  type=float, default=0.30,
                   help="Maximum absolute terrain height in metres (default 0.30)")
    p.add_argument("--max_step",    type=float, default=0.10,
                   help="Maximum local step height in metres (default 0.10)")
    p.add_argument("--max_incline", type=float, default=25.0,
                   help="Maximum slope anywhere on map in degrees (default 25.0)")
    p.add_argument("--avg_incline", type=float, default=10.0,
                   help="Target average slope across map in degrees (default 10.0)")
    p.add_argument("--steps",       action="store_true",
                   help="Add discrete rectangular step features")
    p.add_argument("--n_steps",     type=int,   default=3,
                   help="Number of step features (default 3, requires --steps)")
    p.add_argument("--seed",        type=int,   default=None,
                   help="RNG seed for reproducibility (default random)")
    p.add_argument("--out_dir",     type=str,   default="/tmp/terrain",
                   help="Output directory (default /tmp/terrain)")
    p.add_argument("--name",        type=str,   default="terrain",
                   help="Base filename for outputs (default terrain)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    gen = TerrainGenerator(
        size=args.size,
        resolution=args.resolution,
        max_height=args.max_height,
        max_step=args.max_step,
        max_incline=args.max_incline,
        avg_incline=args.avg_incline,
        steps=args.steps,
        n_steps=args.n_steps,
        seed=args.seed,
        out_dir=args.out_dir,
        name=args.name,
    )
    gen.generate()
