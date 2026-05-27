from __future__ import annotations
from typing import Dict
import torch
import torch.nn as nn

from .model import HLASurvivalModel


def _scalar_risk(out: torch.Tensor) -> torch.Tensor:
    """Reduce model output to a single scalar so we can backprop."""
    if out.size(-1) == 1:
        return out.sum()
    probs = torch.softmax(out, dim=-1)
    bin_centers = torch.arange(probs.size(1), device=probs.device).float() + 0.5
    expected = (probs * bin_centers).sum(dim=-1)
    return -expected.sum()


def integrated_gradients_clinical(
    model: HLASurvivalModel,
    batch: Dict[str, torch.Tensor],
    n_steps: int = 32,
    baseline: torch.Tensor = None,
) -> torch.Tensor:
    """Integrated gradients over clinical features. Returns (B, n_clinical)."""
    model.eval()
    x = batch["clinical"]
    if baseline is None:
        baseline = torch.zeros_like(x)

    total = torch.zeros_like(x)
    alphas = torch.linspace(0.0, 1.0, n_steps, device=x.device)
    for a in alphas:
        x_a = (baseline + a * (x - baseline)).detach().requires_grad_(True)
        out = model({**batch, "clinical": x_a})
        scalar = _scalar_risk(out)
        grad = torch.autograd.grad(scalar, x_a)[0]
        total = total + grad
    avg = total / n_steps
    return (avg * (x - baseline)).detach()


def embedding_attributions(
    model: HLASurvivalModel,
    batch: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Single backward pass capturing grad×embedding for alleles and HLA sequences.

    Returns:
      - allele_donor:   (B, n_allele_slots) attribution per donor allele
      - allele_recip:   (B, n_allele_slots) attribution per recipient allele
      - seq_donor:      (B, n_allele_slots, L) per-residue saliency for donor sequences
      - seq_recip:      (B, n_allele_slots, L) per-residue saliency for recipient sequences
    """
    model.eval()
    model.zero_grad(set_to_none=True)

    captured = {"allele": [], "token": []}

    def allele_hook(_module, _inp, out):
        out.retain_grad()
        captured["allele"].append(out)

    def token_hook(_module, _inp, out):
        out.retain_grad()
        captured["token"].append(out)

    h1 = model.allele_encoder.emb.register_forward_hook(allele_hook)
    h2 = model.seq_encoder.token_emb.register_forward_hook(token_hook)
    try:
        result = model(batch)
        scalar = _scalar_risk(result)
        scalar.backward()
    finally:
        h1.remove()
        h2.remove()

    if len(captured["allele"]) != 2 or len(captured["token"]) != 2:
        raise RuntimeError(
            f"unexpected hook call counts: alleles={len(captured['allele'])} "
            f"tokens={len(captured['token'])} (expected 2 each)"
        )

    donor_allele_emb, recip_allele_emb = captured["allele"]
    donor_attr = (donor_allele_emb * donor_allele_emb.grad).sum(dim=-1).detach()
    recip_attr = (recip_allele_emb * recip_allele_emb.grad).sum(dim=-1).detach()

    donor_tok_emb, recip_tok_emb = captured["token"]
    donor_seq_sal = (donor_tok_emb * donor_tok_emb.grad).sum(dim=-1).detach()
    recip_seq_sal = (recip_tok_emb * recip_tok_emb.grad).sum(dim=-1).detach()

    B = batch["clinical"].size(0)
    A = donor_attr.size(1)
    L = donor_seq_sal.size(1)
    return {
        "allele_donor": donor_attr,
        "allele_recip": recip_attr,
        "seq_donor": donor_seq_sal.view(B, A, L),
        "seq_recip": recip_seq_sal.view(B, A, L),
    }


def explain(
    model: HLASurvivalModel,
    batch: Dict[str, torch.Tensor],
    n_ig_steps: int = 32,
) -> Dict[str, torch.Tensor]:
    """One-call attribution across all three modalities."""
    out = {"clinical_ig": integrated_gradients_clinical(model, batch, n_steps=n_ig_steps)}
    out.update(embedding_attributions(model, batch))
    return out


def per_locus_importance(
    attributions: torch.Tensor, n_loci: int,
) -> torch.Tensor:
    """Aggregate per-allele attributions to per-locus importance.

    Input shape: (B, 2*n_loci) — two alleles per locus, in locus order.
    Output: (B, n_loci) — absolute attribution summed across the two alleles.
    """
    B, A = attributions.shape
    if A != 2 * n_loci:
        raise ValueError(f"expected {2 * n_loci} allele slots, got {A}")
    return attributions.view(B, n_loci, 2).abs().sum(dim=-1)
