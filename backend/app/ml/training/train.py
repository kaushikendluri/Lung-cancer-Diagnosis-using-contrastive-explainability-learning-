"""Training script for LungNet.

Features:
- Mixed precision (torch.amp) with autocast + GradScaler when on CUDA.
- OneCycle LR schedule with warmup.
- Early stopping on val macro-F1.
- TensorBoard logging.
- Checkpoint saving (best.pt + last.pt).
- ``--quick`` mode: tiny model + few epochs + synthetic data, runs on CPU.

Usage:
    python -m app.ml.training.train --config configs/train.yaml
    python -m app.ml.training.train --config configs/train.yaml --quick
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from app.core.config import PROJECT_ROOT
from app.core.logging import logger, setup_logging
from app.ml.explainability.gradcam3d import GradCAM3D
from app.ml.explainability.losses import CombinedLoss
from app.ml.models.lungnet import build_model
from app.ml.training.dataset import build_loaders
from app.ml.training.evaluate import evaluate


# ----------------------------------------------------------------- helpers
def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def _device(pref: str | None = None) -> torch.device:
    if pref == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _ensure_synthetic_data(raw_dir: Path, num: int = 24, shape: tuple[int, int, int] = (32, 64, 64)) -> None:
    """If the dataset is empty/missing, regenerate synthetic data."""
    if (raw_dir / "labels.csv").exists():
        return
    from app.ml.preprocessing import synthesize

    logger.info("No dataset found at {}. Generating {} synthetic cases...", raw_dir, num)
    raw_dir.mkdir(parents=True, exist_ok=True)
    rng_seed = 42
    args = argparse.Namespace(num=num, out=raw_dir, shape=list(shape), seed=rng_seed)
    # Inline-call the main routine so we don't shell out
    import numpy as np
    import SimpleITK as sitk

    rng = np.random.default_rng(args.seed)
    (raw_dir / "labels.csv").write_text("case_id,label\n", encoding="utf-8")
    classes = ["normal", "benign", "malignant"]
    per_class = max(1, args.num // 3)
    rows: list[str] = []
    counter = 0
    for label in classes:
        for _ in range(per_class):
            case_id = f"case_{counter:04d}_{label}"
            vol, mask = synthesize.synthesize_case(label, tuple(args.shape), rng)
            case_dir = raw_dir / case_id
            case_dir.mkdir(exist_ok=True)
            synthesize.save_nifti(vol, case_dir / "volume.nii.gz")
            synthesize.save_nifti(mask.astype("float32"), case_dir / "mask.nii.gz")
            rows.append(f"{case_id},{label}")
            counter += 1
    with (raw_dir / "labels.csv").open("a", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    logger.info("Synthetic dataset ready: {} cases", counter)


# ----------------------------------------------------------------- training loop
def train(cfg_path: Path, quick: bool = False, device_pref: str | None = None) -> Path:
    setup_logging()
    cfg: dict = yaml.safe_load(open(cfg_path, "r", encoding="utf-8"))

    if quick:
        q = cfg.get("quick", {})
        cfg["optim"]["max_epochs"] = q.get("max_epochs", 2)
        cfg["optim"]["batch_size"] = q.get("batch_size", 2)
        cfg["data"]["image_size"] = q.get("image_size", [48, 48, 32])
        logger.info("Quick mode: epochs={} batch={} shape={}",
                    cfg["optim"]["max_epochs"], cfg["optim"]["batch_size"], cfg["data"]["image_size"])

    device = _device(device_pref)
    logger.info("Device: {}", device)

    # Data ----
    raw_dir = _abs(cfg["data"]["raw_dir"])
    _ensure_synthetic_data(
        raw_dir,
        num=int(cfg.get("quick", {}).get("num_synthetic", 24)) if quick else 60,
        shape=tuple(cfg["data"]["image_size"]),
    )
    train_loader, val_loader, test_loader = build_loaders(
        raw_dir=raw_dir,
        target_shape=tuple(cfg["data"]["image_size"]),
        hu_window=tuple(cfg["data"]["hu_window"]),
        batch_size=int(cfg["optim"]["batch_size"]),
        val_split=float(cfg["data"]["val_split"]),
        test_split=float(cfg["data"]["test_split"]),
        num_workers=0 if quick else int(cfg["data"]["num_workers"]),
    )

    # Model + loss ----
    model = build_model(cfg.get("model", {})).to(device)
    loss_fn = CombinedLoss(
        w_ce=float(cfg["loss"]["w_ce"]),
        w_nt=float(cfg["loss"]["w_nt"]),
        w_ssc=float(cfg["loss"]["w_ssc"]),
        temperature=float(cfg["loss"]["ntxent_temperature"]),
    ).to(device)
    gradcam_for_loss = GradCAM3D(model) if cfg["loss"]["w_ssc"] > 0 else None

    # Optimizer + scheduler ----
    opt_name = cfg["optim"]["optimizer"].lower()
    if opt_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["optim"]["lr"]), weight_decay=float(cfg["optim"]["weight_decay"]))
    elif opt_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["optim"]["lr"]), weight_decay=float(cfg["optim"]["weight_decay"]))
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=float(cfg["optim"]["lr"]), momentum=0.9, weight_decay=float(cfg["optim"]["weight_decay"]))

    epochs = int(cfg["optim"]["max_epochs"])
    steps_per_epoch = max(1, len(train_loader))
    scheduler = None
    if cfg["optim"]["scheduler"] == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=float(cfg["optim"]["lr"]) * 5,
            steps_per_epoch=steps_per_epoch,
            epochs=epochs,
            pct_start=0.2,
        )

    use_amp = bool(cfg["optim"]["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Logging ----
    ckpt_dir = _abs(cfg["callbacks"]["ckpt_dir"])
    log_dir = _abs(cfg["callbacks"]["log_dir"]) / time.strftime("%Y%m%d_%H%M%S")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))

    best_f1: float = -1.0
    patience = int(cfg["callbacks"]["early_stop_patience"])
    bad_epochs = 0
    history: list[dict] = []

    grad_clip = float(cfg["optim"].get("grad_clip", 0.0))

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_start = time.time()
        running = {"total": 0.0, "ce": 0.0, "nt": 0.0, "sal": 0.0}
        for step, (v1, v2, y, _mask) in enumerate(train_loader):
            v1 = v1.to(device); v2 = v2.to(device); y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out1 = model(v1)
                out2 = model(v2)
                loss_out = loss_fn(
                    logits=out1["logits"],
                    labels=y,
                    z1=out1["projection"],
                    z2=out2["projection"],
                    gradcam=gradcam_for_loss,
                    x1=v1,
                    x2=v2,
                )
            scaler.scale(loss_out.total).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()

            running["total"] += float(loss_out.total.item())
            running["ce"]    += float(loss_out.ce.item())
            running["nt"]    += float(loss_out.ntxent.item())
            running["sal"]   += float(loss_out.saliency.item())

            global_step = (epoch - 1) * steps_per_epoch + step
            writer.add_scalar("train/loss_total", float(loss_out.total.item()), global_step)
            writer.add_scalar("train/loss_ce", float(loss_out.ce.item()), global_step)
            writer.add_scalar("train/loss_ntxent", float(loss_out.ntxent.item()), global_step)
            writer.add_scalar("train/loss_saliency", float(loss_out.saliency.item()), global_step)
            writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], global_step)

        # End-of-epoch metrics
        n = max(1, len(train_loader))
        running = {k: v / n for k, v in running.items()}

        # ---- Validation
        val_report = evaluate(
            model,
            val_loader,
            class_names=cfg["data"]["class_names"],
            device=device,
            explainability=False,  # skip during epoch loop for speed
        )
        writer.add_scalar("val/accuracy", val_report.accuracy, epoch)
        writer.add_scalar("val/macro_f1", val_report.macro_f1, epoch)

        elapsed = time.time() - epoch_start
        logger.info(
            "Epoch {}/{}  loss={:.4f} (ce={:.3f} nt={:.3f} sal={:.3f})  val_acc={:.3f} val_f1={:.3f}  [{:.1f}s]",
            epoch, epochs, running["total"], running["ce"], running["nt"], running["sal"],
            val_report.accuracy, val_report.macro_f1, elapsed,
        )
        history.append({
            "epoch": epoch,
            "train_loss": running,
            "val_accuracy": val_report.accuracy,
            "val_f1": val_report.macro_f1,
        })

        # Save last + best
        torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch}, ckpt_dir / "last.pt")
        if val_report.macro_f1 > best_f1:
            best_f1 = val_report.macro_f1
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch, "val_f1": best_f1}, ckpt_dir / "best.pt")
            logger.info("  ↑ new best F1 = {:.4f} — saved best.pt", best_f1)
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                logger.info("Early stopping (no F1 improvement for {} epochs).", patience)
                break

    # Final test evaluation with explainability metrics
    if (ckpt_dir / "best.pt").exists():
        ck = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])

    test_report = evaluate(
        model,
        test_loader,
        class_names=cfg["data"]["class_names"],
        device=device,
        explainability=True,
    )
    test_report.save(ckpt_dir / "test_report.json")
    (ckpt_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    writer.close()

    if gradcam_for_loss is not None:
        gradcam_for_loss.close()

    logger.info("Training complete. Best val F1 = {:.4f}. Test report saved.", best_f1)
    return ckpt_dir / "best.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LungNet.")
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--quick", action="store_true", help="Tiny smoke test config (CPU friendly).")
    parser.add_argument("--device", type=str, default=None, help="cpu | cuda | None (auto)")
    args = parser.parse_args()

    cfg_path = args.config
    if not cfg_path.is_absolute():
        # Try relative to CWD first, then PROJECT_ROOT
        candidate = Path.cwd() / cfg_path
        if not candidate.exists():
            candidate = PROJECT_ROOT / cfg_path
        cfg_path = candidate

    train(cfg_path=cfg_path, quick=args.quick, device_pref=args.device)


if __name__ == "__main__":
    main()
