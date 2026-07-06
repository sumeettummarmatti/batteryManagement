"""
Dataset generation pipeline for the DeepEDH cold-plate surrogate model.

Implements the data pipeline described in Section 3.3 of:
  Ebbs-Picken, Da Silva, Amon, Applied Thermal Engineering 253 (2024) 123599.

Steps
-----
1. Latin Hypercube Sampling -> 1500 random pin-fin designs (Eq. 13)
2. For each design: build geometry -> run Darcy flow + FVM heat CFD
3. Save per-sample .npz files under data/raw/
4. Collate into train/val splits (70/30) as data/train.npz and data/val.npz

Output .npz keys per sample
---------------------------
  geometry   : float32 (2, ny, nx)  [fluid mask, heat-flux map]
  P          : float32 (1, ny, nx)  pressure [Pa]
  u          : float32 (1, ny, nx)  x-velocity [m/s]
  v          : float32 (1, ny, nx)  y-velocity [m/s]
  T          : float32 (1, ny, nx)  temperature [degC]
  fins       : float32 (n_fins, 3)  (x_mm, y_mm, r_mm)

Usage
-----
  python generate_dataset.py [--n-samples 1500] [--workers 1] [--device cpu]
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

# project root on path
sys.path.insert(0, str(Path(__file__).parent))

from config import CONFIG, Config
from src.geometry import GeometryBuilder
from src.sampling import DesignSampler
from src.cfd_solver import FlowHeatSolver, build_heat_flux_map

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
def solve_one(
    idx: int,
    fins: np.ndarray,
    gb: GeometryBuilder,
    solver: FlowHeatSolver,
    qmap: np.ndarray,
) -> dict:
    dom = gb.build(fins)
    fields = solver.solve(dom, qmap)

    geom = np.stack([
        dom.geometry_image(),   # fluid mask (X_s)
        qmap,                   # heat-flux map
    ], axis=0)                  # (2, ny, nx)

    return {
        "geometry": geom,
        "P":  fields.P[None],       # (1, ny, nx)
        "u":  fields.u[None],
        "v":  fields.v[None],
        "T":  fields.T[None],
        "fins": fins.astype(np.float32),
    }


# --------------------------------------------------------------------------- #
def generate(cfg: Config, n_samples: int, out_dir: Path, device: str) -> None:
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    log.info("Sampling %d designs (LHS seed=%d)", n_samples, cfg.dataset.seed)
    sampler = DesignSampler(cfg=cfg, seed=cfg.dataset.seed)
    designs = sampler.sample(n_samples)

    log.info("Building static geometry …")
    gb = GeometryBuilder(cfg)

    log.info("Building heat-flux map …")
    qmap = build_heat_flux_map(cfg)
    log.info("  q mean=%.1f  max=%.1f  W/m^2", qmap.mean(), qmap.max())

    # override device from CLI arg
    import dataclasses
    solver_cfg = dataclasses.replace(cfg.solver, device=device)
    cfg_used = dataclasses.replace(cfg, solver=solver_cfg)
    solver = FlowHeatSolver(cfg_used)
    log.info("Solver device: %s", solver.device)

    t0 = time.time()
    for i, fins in enumerate(designs):
        out_path = raw_dir / f"sample_{i:05d}.npz"
        if out_path.exists():
            log.info("[%d/%d] skip (exists)", i + 1, n_samples)
            continue
        try:
            sample = solve_one(i, fins, gb, solver, qmap)
            np.savez_compressed(str(out_path), **sample)
        except Exception as exc:
            log.warning("[%d/%d] FAILED: %s", i + 1, n_samples, exc)
            continue

        elapsed = time.time() - t0
        eta = elapsed / (i + 1) * (n_samples - i - 1)
        log.info(
            "[%d/%d]  P_max=%6.1f Pa  T_max=%5.1f C  eta=%s",
            i + 1, n_samples,
            sample["P"].max(), sample["T"].max(),
            _fmt_time(eta),
        )

    log.info("Raw files written to %s", raw_dir)


# --------------------------------------------------------------------------- #
def collate(cfg: Config, out_dir: Path) -> None:
    """Collate raw .npz files into train.npz and val.npz (70/30 split)."""
    raw_dir = out_dir / "raw"
    files = sorted(raw_dir.glob("sample_*.npz"))
    if not files:
        log.error("No raw samples found in %s", raw_dir)
        return

    n = len(files)
    rng = np.random.default_rng(cfg.train.seed)
    idx = rng.permutation(n)
    n_train = int(n * cfg.train.train_split)
    train_idx = idx[:n_train]
    val_idx = idx[n_train:]

    log.info("Collating %d samples -> %d train / %d val", n, len(train_idx), len(val_idx))

    def _save_split(indices: np.ndarray, path: Path) -> None:
        arrays: dict[str, list] = {}
        for i in indices:
            d = np.load(str(files[i]))
            for k in d.files:
                arrays.setdefault(k, []).append(d[k])
        stacked = {k: np.stack(v, axis=0) for k, v in arrays.items()}
        np.savez_compressed(str(path), **stacked)
        log.info("  saved %s  (%d samples)", path.name, len(indices))

    _save_split(train_idx, out_dir / "train.npz")
    _save_split(val_idx,   out_dir / "val.npz")
    log.info("Done. Train/val splits saved to %s", out_dir)


# --------------------------------------------------------------------------- #
def _fmt_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DeepEDH dataset")
    parser.add_argument("--n-samples", type=int, default=CONFIG.dataset.n_samples,
                        help="Number of CFD samples (default: %(default)d)")
    parser.add_argument("--out-dir", type=str, default=CONFIG.dataset.out_dir,
                        help="Output directory (default: %(default)s)")
    parser.add_argument("--device", type=str, default="cpu",
                        choices=["cpu", "cuda"],
                        help="Torch device for flow solver (default: %(default)s)")
    parser.add_argument("--collate-only", action="store_true",
                        help="Skip CFD; only collate existing raw files")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)

    if not args.collate_only:
        generate(CONFIG, args.n_samples, out_dir, args.device)

    collate(CONFIG, out_dir)


if __name__ == "__main__":
    main()
