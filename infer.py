"""
Inference and visualization for the DeepEDH cold-plate surrogate model.

Replicates the paper figures (Fig. 8 / Fig. 9 style):
  - Ground-truth CFD fields (P, u, v, T)
  - DeepEDH predicted fields
  - Absolute error maps
  - Per-field R², RMSE, SCC metrics

Usage
-----
  # Run CFD + model prediction on a new random design:
  python infer.py --checkpoint checkpoints/best.pt

  # Use a specific sample from the validation set:
  python infer.py --checkpoint checkpoints/best.pt --data-dir data --sample-idx 0

  # Save figures without showing interactively:
  python infer.py --checkpoint checkpoints/best.pt --save-dir results --no-show
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from mpl_toolkits.axes_grid1 import make_axes_locatable
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))

from config import CONFIG
from src.geometry import GeometryBuilder
from src.sampling import DesignSampler
from src.cfd_solver import FlowHeatSolver, build_heat_flux_map
from src.deepedh import DeepEDH


# --------------------------------------------------------------------------- #
#  Metrics
# --------------------------------------------------------------------------- #

def compute_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    p, g = pred.ravel(), gt.ravel()
    ss_res = ((p - g) ** 2).sum()
    ss_tot = ((g - g.mean()) ** 2).sum()
    r2   = 1.0 - ss_res / (ss_tot + 1e-12)
    rmse = float(np.sqrt(((p - g) ** 2).mean()))
    scc  = float(spearmanr(p, g).statistic)
    return {"R2": r2, "RMSE": rmse, "SCC": scc}


# --------------------------------------------------------------------------- #
#  Load model
# --------------------------------------------------------------------------- #

def load_model(ckpt_path: str | Path, device: str) -> DeepEDH:
    model = DeepEDH(CONFIG).to(device)
    ck = torch.load(str(ckpt_path), map_location=device)
    state = ck["model"] if "model" in ck else ck
    model.load_state_dict(state)
    model.eval()
    return model


# --------------------------------------------------------------------------- #
#  Predict from numpy arrays
# --------------------------------------------------------------------------- #

@torch.no_grad()
def predict(
    model: DeepEDH,
    geometry: np.ndarray,   # (2, ny, nx)  float32
    device: str,
) -> dict[str, np.ndarray]:
    geom  = torch.from_numpy(geometry[None]).to(device)   # (1,2,ny,nx)
    fmask = geom[:, :1]                                   # fluid mask channel

    P_t, vel_t, T_t = model(geom, fmask)

    return {
        "P": P_t[0, 0].cpu().numpy(),
        "u": vel_t[0, 0].cpu().numpy(),
        "v": vel_t[0, 1].cpu().numpy(),
        "T": T_t[0, 0].cpu().numpy(),
    }


# --------------------------------------------------------------------------- #
#  Figure: field comparison  (replicates paper Fig. 8 / Fig. 9 style)
# --------------------------------------------------------------------------- #

FIELD_META = {
    "P": dict(label="Pressure  [Pa]",        cmap="RdYlBu_r",  fmt=".1f"),
    "u": dict(label="x-Velocity  [m s⁻¹]",   cmap="RdBu_r",    fmt=".4f"),
    "v": dict(label="y-Velocity  [m s⁻¹]",   cmap="RdBu_r",    fmt=".4f"),
    "T": dict(label="Temperature  [°C]",      cmap="hot",        fmt=".2f"),
}


def _colorbar(ax, im, fmt=".2f"):
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4%", pad=0.05)
    cb = plt.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=7)
    return cb


def plot_field_comparison(
    gt: dict[str, np.ndarray],
    pred: dict[str, np.ndarray],
    fluid_mask: np.ndarray,
    title_suffix: str = "",
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Plot GT | Prediction | Error for each of P, u, v, T (paper Fig. 8 style)."""
    fields  = ["P", "u", "v", "T"]
    n_rows  = len(fields)
    n_cols  = 3   # GT | Pred | |Error|

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(12, 3.2 * n_rows),
        constrained_layout=True,
    )
    fig.suptitle(f"DeepEDH — Ground Truth vs Prediction{title_suffix}",
                 fontsize=13, fontweight="bold")

    col_titles = ["Ground Truth (CFD)", "Prediction (DeepEDH)", "Absolute Error"]
    for c, ct in enumerate(col_titles):
        axes[0, c].set_title(ct, fontsize=10, fontweight="semibold")

    for r, fname in enumerate(fields):
        meta  = FIELD_META[fname]
        gt_f  = gt[fname]
        pr_f  = pred[fname]
        err_f = np.abs(gt_f - pr_f)

        m = compute_metrics(pr_f, gt_f)

        # shared color range for GT and Pred panels
        vmin = min(gt_f.min(), pr_f.min())
        vmax = max(gt_f.max(), pr_f.max())

        kw = dict(cmap=meta["cmap"], vmin=vmin, vmax=vmax,
                  origin="lower", aspect="auto")

        # GT
        im0 = axes[r, 0].imshow(gt_f,  **kw)
        _colorbar(axes[r, 0], im0, meta["fmt"])
        axes[r, 0].set_ylabel(meta["label"], fontsize=8)

        # Prediction
        im1 = axes[r, 1].imshow(pr_f, **kw)
        _colorbar(axes[r, 1], im1, meta["fmt"])
        axes[r, 1].set_title(
            f'R²={m["R2"]:.4f}   RMSE={m["RMSE"]:{meta["fmt"]}}   SCC={m["SCC"]:.4f}',
            fontsize=7.5,
        )

        # Error — own colour scale (RdPu)
        im2 = axes[r, 2].imshow(err_f, cmap="RdPu",
                                 origin="lower", aspect="auto")
        _colorbar(axes[r, 2], im2, meta["fmt"])
        axes[r, 2].set_title(
            f'max err={err_f.max():{meta["fmt"]}}', fontsize=7.5)

        for ax in axes[r]:
            ax.set_xticks([]); ax.set_yticks([])

    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_geometry(
    fluid_mask: np.ndarray,
    qmap: np.ndarray,
    fins: np.ndarray | None = None,
    title: str = "Cold-plate geometry",
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Plot fluid/solid mask and heat-flux map (paper Fig. 3 style)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    fig.suptitle(title, fontsize=12, fontweight="bold")

    ax = axes[0]
    ax.imshow(fluid_mask, cmap="Greys_r", origin="lower", aspect="auto",
              vmin=0, vmax=1)
    if fins is not None:
        for (fx, fy, fr) in fins:
            px_mm = CONFIG.grid.px_mm
            cx, cy = fx / px_mm, fy / px_mm
            r_px   = fr / px_mm
            circle = plt.Circle((cx, cy), r_px, color="steelblue",
                                 fill=True, alpha=0.7, lw=0.5, ec="navy")
            ax.add_patch(circle)
    ax.set_title("Fluid/solid mask  (X_s)", fontsize=9)
    ax.set_xlabel("x [px]"); ax.set_ylabel("y [px]")

    ax = axes[1]
    im = ax.imshow(qmap, cmap="inferno", origin="lower", aspect="auto")
    _colorbar(ax, im, ".0f")
    ax.set_title("Heat-flux map  q [W m⁻²]", fontsize=9)
    ax.set_xlabel("x [px]")

    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_scatter_metrics(
    all_gt: dict[str, list],
    all_pred: dict[str, list],
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Scatter plots GT vs Pred for each field (paper Fig. 9 style)."""
    fields = ["P", "u", "v", "T"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5), constrained_layout=True)
    fig.suptitle("DeepEDH — GT vs Predicted (validation set)", fontsize=11)

    for ax, fname in zip(axes, fields):
        meta = FIELD_META[fname]
        g = np.concatenate([x.ravel() for x in all_gt[fname]])
        p = np.concatenate([x.ravel() for x in all_pred[fname]])
        m = compute_metrics(p, g)

        lim = [min(g.min(), p.min()), max(g.max(), p.max())]
        ax.scatter(g[::50], p[::50], s=0.5, alpha=0.3, color="steelblue",
                   rasterized=True)
        ax.plot(lim, lim, "r--", lw=0.8, label="y = x")
        ax.set_xlabel(f"CFD  ({meta['label']})", fontsize=8)
        ax.set_ylabel("DeepEDH", fontsize=8)
        ax.set_title(
            f"{fname}\nR²={m['R2']:.4f}  RMSE={m['RMSE']:.4f}  SCC={m['SCC']:.4f}",
            fontsize=8,
        )
        ax.legend(fontsize=7)

    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    if show:
        plt.show()
    plt.close(fig)


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description="DeepEDH inference + visualisation")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt",
                        help="Path to trained model checkpoint (.pt)")
    parser.add_argument("--data-dir",   type=str, default=None,
                        help="Dataset directory containing val.npz. "
                             "If omitted, a fresh CFD solve is used.")
    parser.add_argument("--sample-idx", type=int, default=0,
                        help="Index into val.npz to visualise (default: 0)")
    parser.add_argument("--n-scatter",  type=int, default=50,
                        help="Number of val samples to include in scatter plot")
    parser.add_argument("--device",     type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-dir",   type=str, default="results",
                        help="Directory to save figures (created if needed)")
    parser.add_argument("--no-show",    action="store_true",
                        help="Do not show interactive plots (just save)")
    args = parser.parse_args()

    show = not args.no_show
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load model -------------------------------------------------------- #
    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        print(f"Checkpoint not found: {ckpt}")
        print("Train the model first:  python train.py --data-dir data --epochs 500")
        sys.exit(1)

    print(f"Loading model from {ckpt} ...")
    model  = load_model(ckpt, args.device)
    cfg    = CONFIG
    device = args.device

    # ---- Build heat-flux map (same for all samples) ----------------------- #
    qmap = build_heat_flux_map(cfg)

    # ---- Get ground truth ------------------------------------------------- #
    if args.data_dir is not None:
        # Load from saved dataset
        val_path = Path(args.data_dir) / "val.npz"
        if not val_path.exists():
            print(f"val.npz not found in {args.data_dir}")
            sys.exit(1)
        data = np.load(str(val_path))
        idx  = args.sample_idx
        n_val = data["P"].shape[0]
        if idx >= n_val:
            print(f"sample-idx {idx} >= val size {n_val}"); sys.exit(1)

        geometry = data["geometry"][idx]       # (2, ny, nx)
        gt = {
            "P": data["P"][idx, 0],
            "u": data["u"][idx, 0],
            "v": data["v"][idx, 0],
            "T": data["T"][idx, 0],
        }
        fins = data["fins"][idx]
        fluid_mask = geometry[0]
        title_sfx  = f"  [val sample {idx}/{n_val}]"

    else:
        # Run a fresh CFD solve on a random design
        print("No --data-dir given → running a fresh CFD solve ...")
        sampler = DesignSampler(cfg=cfg, seed=cfg.dataset.seed + 9999)
        fins = sampler.sample(1)[0]
        gb   = GeometryBuilder(cfg)
        dom  = gb.build(fins)

        import dataclasses
        solver_cfg = dataclasses.replace(cfg.solver, device=device)
        cfg2 = dataclasses.replace(cfg, solver=solver_cfg)
        solver = FlowHeatSolver(cfg2)

        print("  Solving flow + heat ...")
        fields = solver.solve(dom, qmap)
        fluid_mask = dom.geometry_image()
        geometry   = np.stack([fluid_mask, qmap], axis=0)
        gt = {
            "P": fields.P,
            "u": fields.u,
            "v": fields.v,
            "T": fields.T,
        }
        print(f"  CFD done.  P_max={fields.P.max():.1f} Pa  "
              f"T_max={fields.T.max():.1f} °C")
        title_sfx = "  [fresh CFD design]"

    # ---- Geometry plot ----------------------------------------------------- #
    plot_geometry(
        fluid_mask, qmap, fins=fins,
        title=f"Cold-plate geometry{title_sfx}",
        save_path=save_dir / "geometry.png",
        show=show,
    )

    # ---- Run inference ----------------------------------------------------- #
    print("Running DeepEDH inference ...")
    pred = predict(model, geometry, device)

    # ---- Print metrics ----------------------------------------------------- #
    print(f"\n{'Field':<6}  {'R²':>8}  {'RMSE':>10}  {'SCC':>8}")
    print("-" * 40)
    for fname in ["P", "u", "v", "T"]:
        m = compute_metrics(pred[fname], gt[fname])
        print(f"{fname:<6}  {m['R2']:>8.4f}  {m['RMSE']:>10.4f}  {m['SCC']:>8.4f}")

    # ---- Field comparison plot --------------------------------------------- #
    plot_field_comparison(
        gt, pred, fluid_mask,
        title_suffix=title_sfx,
        save_path=save_dir / "field_comparison.png",
        show=show,
    )

    # ---- Scatter plot over multiple validation samples --------------------- #
    if args.data_dir is not None:
        data = np.load(str(val_path))
        n_scatter = min(args.n_scatter, data["P"].shape[0])
        print(f"\nBuilding scatter plots over {n_scatter} validation samples ...")
        all_gt   = {f: [] for f in ["P","u","v","T"]}
        all_pred = {f: [] for f in ["P","u","v","T"]}

        for i in range(n_scatter):
            geom_i = data["geometry"][i]
            pr_i   = predict(model, geom_i, device)
            all_gt["P"].append(data["P"][i, 0])
            all_gt["u"].append(data["u"][i, 0])
            all_gt["v"].append(data["v"][i, 0])
            all_gt["T"].append(data["T"][i, 0])
            for f in ["P","u","v","T"]:
                all_pred[f].append(pr_i[f])

        plot_scatter_metrics(
            all_gt, all_pred,
            save_path=save_dir / "scatter_metrics.png",
            show=show,
        )

    print(f"\nDone. Figures saved to:  {save_dir}/")


if __name__ == "__main__":
    main()
