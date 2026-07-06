"""
Visualize CFD ground-truth fields for a set of cold-plate designs.

Shows the same style as the paper's physics field plots (pressure, velocity
speed, temperature) for one or more samples — useful to inspect the dataset
quality before training any model.

Usage
-----
  # Fresh random designs (no dataset needed):
  python visualize_cfd.py --n-designs 4

  # From an existing dataset:
  python visualize_cfd.py --data-dir data --n-designs 4

  # Save without interactive display:
  python visualize_cfd.py --n-designs 4 --save-dir results --no-show
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, str(Path(__file__).parent))

from config import CONFIG
from src.geometry import GeometryBuilder
from src.sampling import DesignSampler
from src.cfd_solver import FlowHeatSolver, build_heat_flux_map


# --------------------------------------------------------------------------- #

def _ishow(ax, data, cmap, title, unit="", origin="lower"):
    im = ax.imshow(data, cmap=cmap, origin=origin, aspect="auto")
    ax.set_title(f"{title}", fontsize=8, pad=3)
    ax.set_xticks([]); ax.set_yticks([])
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=6.5)
    if unit:
        cb.set_label(unit, fontsize=6.5)
    return im


def plot_single_design(
    fluid_mask: np.ndarray,
    P: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    T: np.ndarray,
    qmap: np.ndarray,
    fins: np.ndarray | None = None,
    label: str = "",
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    speed = np.sqrt(u ** 2 + v ** 2)

    fig = plt.figure(figsize=(14, 7))
    fig.suptitle(
        f"Cold-plate CFD ground truth  {label}",
        fontsize=12, fontweight="bold",
    )
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    ax5 = fig.add_subplot(gs[1, 2])

    # geometry
    im = ax0.imshow(fluid_mask, cmap="Greys_r", origin="lower", aspect="auto")
    ax0.set_title("Fluid/Solid mask  (X_s)", fontsize=8)
    ax0.set_xticks([]); ax0.set_yticks([])
    if fins is not None:
        px_mm = CONFIG.grid.px_mm
        for (fx, fy, fr) in fins:
            c = plt.Circle((fx/px_mm, fy/px_mm), fr/px_mm,
                           color="steelblue", alpha=0.6, lw=0.4, ec="navy")
            ax0.add_patch(c)

    # heat flux
    _ishow(ax1, qmap, "inferno", "Heat-flux map  q", unit="W m⁻²")

    # pressure
    _ishow(ax2, P, "RdYlBu_r", "Pressure  P", unit="Pa")

    # speed
    _ishow(ax3, speed, "YlOrRd", "Velocity speed  |u|", unit="m s⁻¹")

    # velocity x
    lim = max(abs(u.min()), abs(u.max()))
    im4 = ax4.imshow(u, cmap="RdBu_r", vmin=-lim, vmax=lim,
                     origin="lower", aspect="auto")
    ax4.set_title("x-Velocity  u", fontsize=8); ax4.set_xticks([]); ax4.set_yticks([])
    plt.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04).ax.tick_params(labelsize=6.5)

    # temperature
    _ishow(ax5, T, "hot", "Temperature  T", unit="°C")

    # annotate extremes
    info = (
        f"P: {P.min():.1f}–{P.max():.1f} Pa  |  "
        f"speed max: {speed.max():.4f} m/s  |  "
        f"T: {T.min():.1f}–{T.max():.1f} °C  (ΔT={T.max()-T.min():.1f} K)"
    )
    fig.text(0.5, 0.01, info, ha="center", fontsize=8, color="0.3")

    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_multi_temperature(
    temps: list[np.ndarray],
    labels: list[str],
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Show temperature fields for multiple designs side by side (paper Fig. style)."""
    n = len(temps)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 5), constrained_layout=True)
    if n == 1:
        axes = [axes]
    fig.suptitle("Temperature field  T [°C] — multiple designs", fontsize=11)

    vmin = min(T.min() for T in temps)
    vmax = max(T.max() for T in temps)
    for ax, T, lbl in zip(axes, temps, labels):
        im = ax.imshow(T, cmap="hot", origin="lower", aspect="auto",
                       vmin=vmin, vmax=vmax)
        ax.set_title(lbl, fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=6)

    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    if show:
        plt.show()
    plt.close(fig)


# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize CFD ground truth")
    parser.add_argument("--data-dir",   type=str, default=None,
                        help="Dataset directory with raw/*.npz files. "
                             "If omitted, fresh designs are solved on-the-fly.")
    parser.add_argument("--n-designs",  type=int, default=4,
                        help="Number of designs to visualise")
    parser.add_argument("--start-idx",  type=int, default=0,
                        help="Start index when reading from dataset")
    parser.add_argument("--device",     type=str, default="cpu",
                        help="Torch device for fresh CFD solves (cpu/cuda)")
    parser.add_argument("--save-dir",   type=str, default="results",
                        help="Directory to save figures")
    parser.add_argument("--no-show",    action="store_true",
                        help="Do not display interactive windows")
    args = parser.parse_args()

    show     = not args.no_show
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    cfg      = CONFIG

    qmap = build_heat_flux_map(cfg)

    # ---- collect samples -------------------------------------------------- #
    samples = []

    if args.data_dir is not None:
        raw_dir = Path(args.data_dir) / "raw"
        files   = sorted(raw_dir.glob("sample_*.npz"))
        chosen  = files[args.start_idx: args.start_idx + args.n_designs]
        if not chosen:
            print(f"No raw files found in {raw_dir}"); sys.exit(1)
        for f in chosen:
            d = np.load(str(f))
            samples.append({
                "P": d["P"][0] if d["P"].ndim == 3 else d["P"],
                "u": d["u"][0] if d["u"].ndim == 3 else d["u"],
                "v": d["v"][0] if d["v"].ndim == 3 else d["v"],
                "T": d["T"][0] if d["T"].ndim == 3 else d["T"],
                "fluid_mask": d["geometry"][0] if d["geometry"].ndim == 3 else d["geometry"][0],
                "fins": d.get("fins", None),
                "label": f.stem,
            })
    else:
        # Fresh CFD solves
        import dataclasses
        solver_cfg = dataclasses.replace(cfg.solver, device=args.device)
        cfg2       = dataclasses.replace(cfg, solver=solver_cfg)
        solver     = FlowHeatSolver(cfg2)
        gb         = GeometryBuilder(cfg)
        sampler    = DesignSampler(cfg=cfg, seed=cfg.dataset.seed)
        designs    = sampler.sample(args.n_designs)

        for k, fins in enumerate(designs):
            print(f"  Solving design {k+1}/{args.n_designs} ...")
            dom    = gb.build(fins)
            fields = solver.solve(dom, qmap)
            samples.append({
                "P": fields.P, "u": fields.u, "v": fields.v, "T": fields.T,
                "fluid_mask": dom.geometry_image(),
                "fins": fins,
                "label": f"design_{k}",
            })

    # ---- individual field plots ------------------------------------------- #
    for k, s in enumerate(samples):
        plot_single_design(
            s["fluid_mask"], s["P"], s["u"], s["v"], s["T"], qmap,
            fins=s["fins"], label=s["label"],
            save_path=save_dir / f"cfd_{s['label']}.png",
            show=show,
        )

    # ---- multi-temperature overview --------------------------------------- #
    plot_multi_temperature(
        [s["T"] for s in samples],
        [s["label"] for s in samples],
        save_path=save_dir / "temperature_multi.png",
        show=show,
    )

    print(f"\nAll figures saved to: {save_dir}/")


if __name__ == "__main__":
    main()
