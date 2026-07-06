"""
Training script for the DeepEDH cold-plate surrogate model.

Implements the training procedure from Section 2.2.2:
  - ADAM optimizer, lr=1e-3, weight_decay=1e-4
  - ReduceLROnPlateau, factor=0.1, patience=10, rtol=1e-4
  - Batch size 8, 500 epochs
  - 70/30 train/val split
  - Per-field MSE loss
  - Metrics: R2, RMSE, SCC (Eqs. 23-25)

Usage
-----
  python train.py [--data-dir data] [--epochs 500] [--batch-size 8]
                  [--device cuda] [--field pressure|velocity|temperature|all]
                  [--checkpoint-dir checkpoints]
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))

from config import CONFIG
from src.deepedh import DeepEDH

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  Dataset
# --------------------------------------------------------------------------- #

class ColdPlateDataset(Dataset):
    """Load from a collated .npz file produced by generate_dataset.py."""

    def __init__(self, npz_path: str | Path):
        data = np.load(str(npz_path))
        # (N, 2, ny, nx)
        self.geometry   = torch.from_numpy(data["geometry"])
        self.P          = torch.from_numpy(data["P"])
        self.u          = torch.from_numpy(data["u"])
        self.v          = torch.from_numpy(data["v"])
        self.T          = torch.from_numpy(data["T"])
        # fluid mask: channel 0 of geometry (1=fluid, 0=solid)
        self.fluid_mask = self.geometry[:, :1]   # (N, 1, ny, nx)

    def __len__(self) -> int:
        return len(self.geometry)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "geometry":   self.geometry[idx],
            "fluid_mask": self.fluid_mask[idx],
            "P":  self.P[idx],
            "u":  self.u[idx],
            "v":  self.v[idx],
            "T":  self.T[idx],
        }


# --------------------------------------------------------------------------- #
#  Metrics  (Eqs. 23-25)
# --------------------------------------------------------------------------- #

def r2_score(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Coefficient of determination R^2."""
    ss_res = ((pred - target) ** 2).sum().item()
    ss_tot = ((target - target.mean()) ** 2).sum().item()
    return 1.0 - ss_res / (ss_tot + 1e-12)


def rmse(pred: torch.Tensor, target: torch.Tensor) -> float:
    return ((pred - target) ** 2).mean().sqrt().item()


def scc(pred: torch.Tensor, target: torch.Tensor,
        max_pixels: int = 50_000) -> float:
    """Spearman correlation coefficient (subsampled to avoid RAM exhaustion)."""
    p = pred.detach().cpu().numpy().ravel()
    t = target.detach().cpu().numpy().ravel()
    if len(p) > max_pixels:
        idx = np.random.default_rng(0).choice(len(p), max_pixels, replace=False)
        p, t = p[idx], t[idx]
    result = spearmanr(p, t)
    return float(result.statistic)


# --------------------------------------------------------------------------- #
#  Training loop
# --------------------------------------------------------------------------- #

def train_epoch_field(
    net: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    field: str,
    scaler: torch.amp.GradScaler | None = None,
) -> float:
    """Train a single field network for one epoch with optional AMP."""
    net.train()
    total = 0.0
    use_amp = scaler is not None and device == "cuda"

    for batch in loader:
        geom  = batch["geometry"].to(device)
        fmask = batch["fluid_mask"].to(device)

        if field == "P":
            target = batch["P"].to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = net(geom, fmask)
                loss = nn.functional.mse_loss(pred, target)
        elif field == "vel":
            gt_u   = batch["u"].to(device)
            gt_v   = batch["v"].to(device)
            target = torch.cat([gt_u, gt_v], dim=1)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = net(geom, fmask)
                loss = nn.functional.mse_loss(pred, target)
        else:
            gt_u    = batch["u"].to(device)
            gt_v    = batch["v"].to(device)
            gt_vel  = torch.cat([gt_u, gt_v], dim=1)
            T_input = torch.cat([geom, gt_vel], dim=1)
            target  = batch["T"].to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred = net(T_input, fluid_mask=None)
                loss = nn.functional.mse_loss(pred, target)

        optimizer.zero_grad()
        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total += loss.item()

    return total / len(loader)


@torch.no_grad()
def eval_field(
    net: nn.Module,
    loader: DataLoader,
    device: str,
    field: str,
) -> dict[str, float]:
    net.eval()
    preds, gts = [], []
    total_loss = 0.0

    for batch in loader:
        geom  = batch["geometry"].to(device)
        fmask = batch["fluid_mask"].to(device)

        if field == "P":
            gt   = batch["P"].to(device)
            pred = net(geom, fmask)
        elif field == "vel":
            gt_u  = batch["u"].to(device)
            gt_v  = batch["v"].to(device)
            gt    = torch.cat([gt_u, gt_v], dim=1)
            pred  = net(geom, fmask)
        else:
            gt_u  = batch["u"].to(device)
            gt_v  = batch["v"].to(device)
            gt_vel = torch.cat([gt_u, gt_v], dim=1)
            T_input = torch.cat([geom, gt_vel], dim=1)
            gt   = batch["T"].to(device)
            pred = net(T_input, fluid_mask=None)

        loss = nn.functional.mse_loss(pred, gt)
        total_loss += loss.item()
        preds.append(pred.cpu()); gts.append(gt.cpu())

    pp = torch.cat(preds); gg = torch.cat(gts)
    prefix = field
    return {
        f"loss_{prefix}":   total_loss / len(loader),
        f"R2_{prefix}":     r2_score(pp, gg),
        f"RMSE_{prefix}":   rmse(pp, gg),
        f"SCC_{prefix}":    scc(pp, gg),
    }


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description="Train DeepEDH surrogate")
    parser.add_argument("--data-dir",       type=str, default="data")
    parser.add_argument("--epochs",         type=int, default=CONFIG.train.epochs)
    parser.add_argument("--batch-size",     type=int, default=2)
    parser.add_argument("--lr",             type=float, default=CONFIG.train.lr)
    parser.add_argument("--weight-decay",   type=float, default=CONFIG.train.weight_decay)
    parser.add_argument("--device",         type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--resume",         type=str, default=None,
                        help="Path to checkpoint to resume from")
    args = parser.parse_args()

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = args.device
    cfg = CONFIG

    # ---- data ------------------------------------------------------------ #
    train_path = Path(args.data_dir) / "train.npz"
    val_path   = Path(args.data_dir) / "val.npz"
    if not train_path.exists() or not val_path.exists():
        log.error("Dataset not found. Run generate_dataset.py first.")
        sys.exit(1)

    train_ds = ColdPlateDataset(train_path)
    val_ds   = ColdPlateDataset(val_path)
    pin = (device == "cuda")
    train_dl = DataLoader(train_ds, batch_size=args.batch_size,
                          shuffle=True,  num_workers=0, pin_memory=pin)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch_size,
                          shuffle=False, num_workers=0, pin_memory=pin)
    log.info("Dataset: %d train / %d val", len(train_ds), len(val_ds))

    # ---- model ----------------------------------------------------------- #
    torch.cuda.empty_cache()
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    model = DeepEDH(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("Model: %d parameters", n_params)

    # AMP grad scaler — halves activation memory on CUDA
    scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None
    if scaler:
        log.info("AMP (mixed precision) enabled")

    # ---- per-field optimizers and schedulers -------------------------------- #
    fields = [("P",   model.net_P),
              ("vel", model.net_vel),
              ("T",   model.net_T)]

    optimizers = {}
    schedulers = {}
    for fname, net in fields:
        opt = torch.optim.Adam(net.parameters(), lr=args.lr,
                               weight_decay=args.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min",
            factor=cfg.train.sched_factor,
            patience=cfg.train.sched_patience,
            threshold=cfg.train.sched_rtol,
            threshold_mode="rel",
        )
        optimizers[fname] = opt
        schedulers[fname] = sched

    start_epoch = 0
    best_val_loss = float("inf")

    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"])
        for fname in ("P", "vel", "T"):
            if fname in ck.get("optimizers", {}):
                optimizers[fname].load_state_dict(ck["optimizers"][fname])
            if fname in ck.get("schedulers", {}):
                schedulers[fname].load_state_dict(ck["schedulers"][fname])
        start_epoch = ck["epoch"] + 1
        best_val_loss = ck.get("best_val_loss", float("inf"))
        log.info("Resumed from epoch %d", start_epoch)

    # ---- training loop --------------------------------------------------- #
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()

        # train and evaluate each field independently
        train_losses = {}
        val_metrics_all = {}
        for fname, net in fields:
            tl = train_epoch_field(net, train_dl, optimizers[fname], device, fname, scaler)
            train_losses[fname] = tl
            vm = eval_field(net, val_dl, device, fname)
            val_metrics_all.update(vm)
            schedulers[fname].step(vm[f"loss_{fname}"])

        lr_now = optimizers["P"].param_groups[0]["lr"]
        elapsed = time.time() - t0
        total_val = sum(val_metrics_all[f"loss_{f}"] for f in ("P", "vel", "T"))

        log.info(
            "Epoch %3d/%d  train(P=%.4f vel=%.4f T=%.4f)  "
            "val(P=%.4f vel=%.4f T=%.4f)  "
            "R2(P=%.3f vel=%.3f T=%.3f)  lr=%.2e  t=%.1fs",
            epoch + 1, args.epochs,
            train_losses["P"], train_losses["vel"], train_losses["T"],
            val_metrics_all["loss_P"], val_metrics_all["loss_vel"],
            val_metrics_all["loss_T"],
            val_metrics_all["R2_P"], val_metrics_all["R2_vel"],
            val_metrics_all["R2_T"],
            lr_now, elapsed,
        )

        # save best checkpoint
        if total_val < best_val_loss:
            best_val_loss = total_val
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizers": {f: optimizers[f].state_dict() for f in ("P","vel","T")},
                "schedulers": {f: schedulers[f].state_dict() for f in ("P","vel","T")},
                "best_val_loss": best_val_loss,
                "val_metrics": val_metrics_all,
            }, ckpt_dir / "best.pt")
            log.info("  -> new best (val_total=%.4f)", best_val_loss)

        # periodic checkpoint every 50 epochs
        if (epoch + 1) % 50 == 0:
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "best_val_loss": best_val_loss,
            }, ckpt_dir / f"epoch_{epoch+1:04d}.pt")

    log.info("Training complete. Best total val loss: %.4f", best_val_loss)

    # ---- final evaluation ------------------------------------------------ #
    log.info("Final evaluation on validation set:")
    best_ck = torch.load(ckpt_dir / "best.pt", map_location=device)
    model.load_state_dict(best_ck["model"])
    for fname, net in fields:
        final = eval_field(net, val_dl, device, fname)
        for k, v in final.items():
            log.info("  %-14s : %.4f", k, v)


if __name__ == "__main__":
    main()
