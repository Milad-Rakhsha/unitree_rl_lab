"""One triangulation for the rigid contacts, privileged scan and local sand mask."""

import numpy as np
import trimesh
from functools import lru_cache
from scipy.ndimage import gaussian_filter

from isaaclab.terrains import TerrainGenerator

SIDE = 64
X0, Y0 = 60, -96
RES = 8  # cells per metre
RELIEF = (0.008, 0.024)


@lru_cache(maxsize=1)
def floor_grid():
    """West to east, south to north. The central square is the level control."""
    n = SIDE * RES
    grid = np.zeros((n + 1, 3 * n + 1), dtype=np.float32)
    rng = np.random.default_rng(42)
    for offset, amplitude in zip((0, 2 * n), RELIEF, strict=True):
        field = np.zeros((n + 1, n + 1))
        for sigma, weight in ((3.5, 1.0), (0.85, 0.55)):
            texture = gaussian_filter(rng.normal(size=field.shape), sigma)
            field += weight * texture / texture.std()
        grid[1:n, offset + 1 : offset + n] = amplitude * np.clip(0.5 + field[1:n, 1:n] / 5.0, 0, 1)
    return grid


def support_mesh():
    z = floor_grid()
    x, y = np.indices(z.shape, dtype=np.float32)
    vertices = np.column_stack(((X0 + x / RES).ravel(), (Y0 + y / RES).ravel(), z.ravel()))
    stride = z.shape[1]
    a = np.arange(z.size, dtype=np.int32).reshape(z.shape)[:-1, :-1].ravel()
    b, c, d = a + stride, a + 1, a + stride + 1
    faces = np.vstack((np.column_stack((a, b, d)), np.column_stack((a, d, c))))
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


class MixedTerrain(TerrainGenerator):
    def __init__(self, cfg, device="cpu"):
        super().__init__(cfg, device)
        if (cfg.num_rows, cfg.num_cols, tuple(cfg.size), cfg.border_width) != (10, 20, (8, 8), 20):
            raise ValueError("Check the control and buried-floor locations before resizing the rough grid")
        self.terrain_mesh = trimesh.util.concatenate([self.terrain_mesh, support_mesh()])
