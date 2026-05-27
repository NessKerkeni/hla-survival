"""End-to-end demo on synthetic data.

Exercises training, k-fold cross-validation, calibration, and explainability.
Run from the parent directory:
    python -m hla_survival.demo
"""
from __future__ import annotations
import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import Config
from .data import HLATransplantDataset, make_synthetic_records
from .train import train, predict_risks, cross_validate, resolve_device
from .calibration import (
    breslow_baseline_hazard, predict_survival, calibration_curve, integrated_brier_score,
)
from .explain import explain, per_locus_importance


def _build_cfg() -> Config:
    cfg = Config()
    cfg.sequence.max_len = 48
    cfg.sequence.d_model = 64
    cfg.sequence.n_heads = 4
    cfg.sequence.n_layers = 1
    cfg.allele.n_alleles = 300
    cfg.train.n_epochs = 8
    cfg.train.batch_size = 16
    cfg.train.device = "cpu"
    return cfg


def main() -> None:
    cfg = _build_cfg()

    print("[demo] generating synthetic data...")
    train_records = make_synthetic_records(n=240, seq_len=cfg.sequence.max_len, seed=1)
    val_records = make_synthetic_records(n=80, seq_len=cfg.sequence.max_len, seed=2)
    print(f"[demo] train={len(train_records)} val={len(val_records)}")

    print("\n[demo] === single-fit training ===")
    model = train(cfg, train_records, val_records)

    val_ds = HLATransplantDataset(val_records, seq_max_len=cfg.sequence.max_len,
                                  loci=tuple(cfg.sequence.loci))
    val_loader = DataLoader(val_ds, batch_size=cfg.train.batch_size, shuffle=False)
    pred = predict_risks(model, val_loader, cfg)

    if cfg.survival.head_type == "cox":
        print("\n[demo] === calibration via Breslow baseline (Cox head) ===")
        bt, H0 = breslow_baseline_hazard(pred["risks"], pred["times"], pred["events"])
        t_horizon = float(np.median(pred["times"]))
        surv_at_h = predict_survival(pred["risks"], bt, H0, np.array([t_horizon])).flatten()
        pred_means, obs_kms = calibration_curve(
            surv_at_h, pred["times"], pred["events"], t_horizon=t_horizon, n_groups=4,
        )
        print(f"[demo] horizon t = {t_horizon:.2f} years")
        for p, o in zip(pred_means, obs_kms):
            print(f"  predicted S = {p:.3f}  |  observed KM S = {o:.3f}")

        t_grid = np.linspace(0.5, min(10.0, pred["times"].max()), 12)
        surv_matrix = predict_survival(pred["risks"], bt, H0, t_grid)
        ibs = integrated_brier_score(surv_matrix, t_grid, pred["times"], pred["events"])
        print(f"[demo] integrated brier score: {ibs:.4f}  (lower is better)")

    print("\n[demo] === k-fold cross-validation (3 folds) ===")
    cv_cfg = _build_cfg()
    cv_cfg.train.n_epochs = 4
    cv_result = cross_validate(cv_cfg, train_records, n_folds=3, verbose=True)
    print(f"[demo] CV C-index: {cv_result['mean_c_index']:.4f} "
          f"± {cv_result['std_c_index']:.4f}")

    print("\n[demo] === explainability on first val batch ===")
    device = resolve_device(cfg)
    explain_batch = {k: v.to(device) for k, v in next(iter(val_loader)).items()}
    attrs = explain(model, explain_batch, n_ig_steps=8)
    print(f"[demo] clinical IG       shape: {tuple(attrs['clinical_ig'].shape)}")
    print(f"[demo] allele donor attr shape: {tuple(attrs['allele_donor'].shape)}")
    print(f"[demo] seq donor sal     shape: {tuple(attrs['seq_donor'].shape)}")

    n_loci = len(cfg.sequence.loci)
    locus_imp = per_locus_importance(attrs["allele_donor"], n_loci=n_loci)
    mean_imp = locus_imp.mean(dim=0).cpu().numpy()
    print("[demo] mean per-locus donor allele importance:")
    for loc, imp in zip(cfg.sequence.loci, mean_imp):
        print(f"  HLA-{loc}: {imp:.4f}")

    print("\n[demo] done.")


if __name__ == "__main__":
    main()
