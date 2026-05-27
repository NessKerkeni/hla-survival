from __future__ import annotations
from typing import List, Optional, Dict
import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import Config
from .data import HLATransplantDataset, TransplantRecord
from .model import HLASurvivalModel
from .losses import cox_ph_loss, deephit_loss
from .metrics import concordance_index


def resolve_device(cfg: Config) -> torch.device:
    if cfg.train.device == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device) for k, v in batch.items()}


def risk_scores(logits: torch.Tensor, cfg: Config) -> torch.Tensor:
    if cfg.survival.head_type == "cox":
        return logits.view(-1)
    probs = torch.softmax(logits, dim=-1)
    bin_centers = torch.arange(probs.size(1), device=probs.device).float() + 0.5
    expected_bin = (probs * bin_centers).sum(dim=-1)
    return -expected_bin


def train(
    cfg: Config,
    train_records: List[TransplantRecord],
    val_records: Optional[List[TransplantRecord]] = None,
    verbose: bool = True,
) -> HLASurvivalModel:
    device = resolve_device(cfg)
    torch.manual_seed(cfg.train.seed)

    train_ds = HLATransplantDataset(
        train_records, seq_max_len=cfg.sequence.max_len, loci=tuple(cfg.sequence.loci),
    )
    train_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True, drop_last=False)

    val_loader = None
    if val_records is not None:
        val_ds = HLATransplantDataset(
            val_records, seq_max_len=cfg.sequence.max_len, loci=tuple(cfg.sequence.loci),
        )
        val_loader = DataLoader(val_ds, batch_size=cfg.train.batch_size, shuffle=False)

    model = HLASurvivalModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)

    for epoch in range(cfg.train.n_epochs):
        model.train()
        running, n_batches = 0.0, 0
        for batch in train_loader:
            batch = _to_device(batch, device)
            logits = model(batch)
            if cfg.survival.head_type == "cox":
                loss = cox_ph_loss(logits, batch["time"], batch["event"])
            else:
                loss = deephit_loss(
                    logits, batch["time"], batch["event"],
                    t_max=cfg.survival.t_max_years,
                    n_bins=cfg.survival.n_time_bins,
                    rank_alpha=cfg.survival.deephit_rank_alpha,
                )
            opt.zero_grad()
            loss.backward()
            if cfg.train.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            opt.step()
            running += loss.item()
            n_batches += 1

        if verbose:
            msg = f"epoch {epoch + 1:3d} | train_loss={running / max(n_batches, 1):.4f}"
            if val_loader is not None:
                val_m = evaluate(model, val_loader, cfg, device)
                msg += f" | val_cidx={val_m['c_index']:.4f}"
            print(msg)

    return model


@torch.no_grad()
def predict_risks(
    model: HLASurvivalModel,
    loader: DataLoader,
    cfg: Config,
    device: Optional[torch.device] = None,
) -> Dict[str, np.ndarray]:
    if device is None:
        device = resolve_device(cfg)
    model.eval()
    all_risks, all_times, all_events = [], [], []
    for batch in loader:
        batch = _to_device(batch, device)
        logits = model(batch)
        all_risks.append(risk_scores(logits, cfg).cpu().numpy())
        all_times.append(batch["time"].cpu().numpy())
        all_events.append(batch["event"].cpu().numpy())
    return {
        "risks": np.concatenate(all_risks),
        "times": np.concatenate(all_times),
        "events": np.concatenate(all_events),
    }


def evaluate(
    model: HLASurvivalModel,
    loader: DataLoader,
    cfg: Config,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    pred = predict_risks(model, loader, cfg, device)
    return {"c_index": concordance_index(pred["risks"], pred["times"], pred["events"])}


def cross_validate(
    cfg: Config,
    records: List[TransplantRecord],
    n_folds: int = 5,
    verbose: bool = False,
) -> Dict[str, object]:
    """K-fold cross-validation. Returns per-fold C-index plus mean/std."""
    rng = np.random.default_rng(cfg.train.seed)
    n = len(records)
    indices = rng.permutation(n)
    folds = np.array_split(indices, n_folds)

    per_fold = []
    fold_models = []
    for k in range(n_folds):
        val_idx = folds[k]
        train_idx = np.concatenate([folds[j] for j in range(n_folds) if j != k])
        train_records = [records[i] for i in train_idx]
        val_records = [records[i] for i in val_idx]

        if verbose:
            print(f"[cv] fold {k + 1}/{n_folds}: train={len(train_records)} val={len(val_records)}")

        model = train(cfg, train_records, val_records=None, verbose=False)
        val_ds = HLATransplantDataset(
            val_records, seq_max_len=cfg.sequence.max_len, loci=tuple(cfg.sequence.loci),
        )
        val_loader = DataLoader(val_ds, batch_size=cfg.train.batch_size, shuffle=False)
        metrics = evaluate(model, val_loader, cfg)
        per_fold.append(metrics["c_index"])
        fold_models.append(model)
        if verbose:
            print(f"[cv] fold {k + 1} c-index = {metrics['c_index']:.4f}")

    per_fold_arr = np.array(per_fold)
    return {
        "per_fold_c_index": per_fold_arr,
        "mean_c_index": float(per_fold_arr.mean()),
        "std_c_index": float(per_fold_arr.std()),
        "models": fold_models,
    }
