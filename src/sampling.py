"""
Latin Hypercube Sampling of pin-fin cold-plate designs with constraint repair.

Implements the design variables and constraints of Eq. 13:
  variables : pin-fin centres (x_i, y_i) and radii r_i  for i = 1..n
  c_{l1,l2} : centres within the constrained channel region (Fig. 3a)
  c_{l3}    : minimum distance from the central wall
  c_{l4}    : sqrt((x_i-x_j)^2 + (y_i-y_j)^2) >= r_i + r_j + D_factor   (i != j)
  c_{l5}    : r_min < r_i < r_max

Per the paper (Section 2.2.1) raw LHS points often violate the constraints
(fins intersecting each other or the wall, Fig. 3b); an iterative procedure
minimally adjusts the fins until all constraints hold (Fig. 3c).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import qmc
from scipy import ndimage

from config import Config, CONFIG
from src.geometry import GeometryBuilder


class DesignSampler:
    def __init__(self, cfg: Config = CONFIG, seed: int | None = None):
        self.cfg = cfg
        self.gb = GeometryBuilder(cfg)
        self.seed = seed if seed is not None else cfg.dataset.seed

        # valid-centre region as a signed-distance-like lookup for repair
        self.region = self.gb.channel_region()             # (ny, nx) bool
        # distance (mm) from each cell to the nearest invalid cell;
        # a fin centre is valid where region is True.
        self._dist_valid = ndimage.distance_transform_edt(
            self.region) * cfg.grid.px_mm

    # ------------------------------------------------------------------ #
    def _in_region(self, xy: np.ndarray) -> np.ndarray:
        """Boolean: are centres (mm) inside the valid channel region?"""
        i = np.clip((xy[:, 0] / self.cfg.grid.px_mm).astype(int), 0,
                    self.cfg.grid.nx - 1)
        j = np.clip((xy[:, 1] / self.cfg.grid.px_mm).astype(int), 0,
                    self.cfg.grid.ny - 1)
        return self.region[j, i]

    def _region_gradient_push(self, xy: np.ndarray) -> np.ndarray:
        """For centres outside the region, return a small push toward valid
        area using the distance transform of the region complement."""
        # distance & nearest-valid indices of complement
        inv = ~self.region
        # for each invalid cell, vector to nearest valid cell
        dist, (jj, ii) = ndimage.distance_transform_edt(
            inv, return_indices=True)
        i = np.clip((xy[:, 0] / self.cfg.grid.px_mm).astype(int), 0,
                    self.cfg.grid.nx - 1)
        j = np.clip((xy[:, 1] / self.cfg.grid.px_mm).astype(int), 0,
                    self.cfg.grid.ny - 1)
        tgt_i = ii[j, i]
        tgt_j = jj[j, i]
        target = np.stack([(tgt_i + 0.5) * self.cfg.grid.px_mm,
                           (tgt_j + 0.5) * self.cfg.grid.px_mm], axis=1)
        return target

    # ------------------------------------------------------------------ #
    def _repair(self, fins: np.ndarray) -> np.ndarray:
        """Iteratively enforce constraints c_l1..c_l5 with minimal moves."""
        pf = self.cfg.pinfin
        d = pf.d_factor_mm
        n = len(fins)
        xy = fins[:, :2].copy()
        r = np.clip(fins[:, 2].copy(), pf.r_min_mm, pf.r_max_mm)  # c_l5

        for _ in range(pf.repair_iters):
            moved = False

            # --- c_l4: pairwise minimum-distance (push overlapping pairs) ---
            diff = xy[:, None, :] - xy[None, :, :]          # (n, n, 2)
            dist = np.sqrt((diff ** 2).sum(-1)) + np.eye(n) * 1e9
            req = r[:, None] + r[None, :] + d               # required gap
            viol = dist < req
            if viol.any():
                moved = True
                push = np.zeros_like(xy)
                for i in range(n):
                    js = np.where(viol[i])[0]
                    for jdx in js:
                        gap = req[i, jdx] - dist[i, jdx]
                        direction = diff[i, jdx] / (dist[i, jdx] + 1e-9)
                        push[i] += 0.5 * gap * direction
                xy = xy + push

            # --- c_l1,l2,l3: keep centres inside the valid region ----------
            outside = ~self._in_region(xy)
            if outside.any():
                moved = True
                target = self._region_gradient_push(xy)
                xy[outside] = (0.5 * xy[outside] + 0.5 * target[outside])

            if not moved:
                break

        # final clamp into the plate bounds
        xy[:, 0] = np.clip(xy[:, 0], pf.r_max_mm, self.cfg.grid.width_mm - pf.r_max_mm)
        xy[:, 1] = np.clip(xy[:, 1], pf.r_max_mm, self.cfg.grid.height_mm - pf.r_max_mm)
        return np.column_stack([xy, r])

    def constraints_satisfied(self, fins: np.ndarray) -> bool:
        pf = self.cfg.pinfin
        xy, r = fins[:, :2], fins[:, 2]
        if (r < pf.r_min_mm - 1e-6).any() or (r > pf.r_max_mm + 1e-6).any():
            return False
        if not self._in_region(xy).all():
            return False
        n = len(fins)
        diff = xy[:, None, :] - xy[None, :, :]
        dist = np.sqrt((diff ** 2).sum(-1)) + np.eye(n) * 1e9
        req = r[:, None] + r[None, :] + pf.d_factor_mm
        return bool((dist >= req - 1e-6).all())

    # ------------------------------------------------------------------ #
    def sample(self, n_samples: int) -> list[np.ndarray]:
        """Return a list of design arrays, each (n_fins, 3) = (x, y, r) in mm."""
        pf = self.cfg.pinfin
        n = pf.n_fins
        dim = 3 * n
        sampler = qmc.LatinHypercube(d=dim, seed=self.seed)
        unit = sampler.random(n_samples)                    # (n_samples, 3n)

        # map unit cube -> physical ranges
        x_lo, x_hi = pf.r_max_mm, self.cfg.grid.width_mm - pf.r_max_mm
        y_lo, y_hi = pf.r_max_mm, self.cfg.grid.height_mm - pf.r_max_mm
        designs = []
        for s in range(n_samples):
            row = unit[s].reshape(n, 3)
            fins = np.empty((n, 3))
            fins[:, 0] = x_lo + row[:, 0] * (x_hi - x_lo)
            fins[:, 1] = y_lo + row[:, 1] * (y_hi - y_lo)
            fins[:, 2] = pf.r_min_mm + row[:, 2] * (pf.r_max_mm - pf.r_min_mm)
            designs.append(self._repair(fins))
        return designs


if __name__ == "__main__":
    sampler = DesignSampler()
    designs = sampler.sample(5)
    for k, d in enumerate(designs):
        ok = sampler.constraints_satisfied(d)
        print(f"design {k}: {len(d)} fins  r=[{d[:,2].min():.1f},"
              f"{d[:,2].max():.1f}] mm  constraints_ok={ok}")
