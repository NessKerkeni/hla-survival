from __future__ import annotations
import torch
import torch.nn.functional as F


def cox_ph_loss(log_hazards: torch.Tensor, times: torch.Tensor, events: torch.Tensor) -> torch.Tensor:
    log_h = log_hazards.view(-1)
    order = torch.argsort(times, descending=True)
    log_h = log_h[order]
    events = events[order]
    log_cum = torch.logcumsumexp(log_h, dim=0)
    n_events = events.sum().clamp(min=1.0)
    return -((log_h - log_cum) * events).sum() / n_events


def deephit_loss(
    logits: torch.Tensor,
    times: torch.Tensor,
    events: torch.Tensor,
    t_max: float,
    n_bins: int,
    rank_alpha: float = 0.5,
    rank_sigma: float = 0.1,
) -> torch.Tensor:
    B = logits.size(0)
    bin_width = t_max / n_bins
    bin_idx = (times / bin_width).clamp(0, n_bins - 1).long()
    probs = F.softmax(logits, dim=-1)
    cum_probs = torch.cumsum(probs, dim=-1)

    p_event = probs.gather(1, bin_idx.unsqueeze(1)).squeeze(1).clamp(min=1e-8)
    cdf_t = cum_probs.gather(1, bin_idx.unsqueeze(1)).squeeze(1).clamp(max=1 - 1e-8)
    p_survive = (1 - cdf_t).clamp(min=1e-8)
    nll = -(events * p_event.log() + (1 - events) * p_survive.log()).mean()

    if rank_alpha <= 0:
        return nll

    cdf_other = cum_probs[:, bin_idx].t()
    cdf_self = cdf_t.unsqueeze(1).expand(B, B)
    t_i = times.unsqueeze(1)
    t_j = times.unsqueeze(0)
    mask = ((t_i < t_j) & events.unsqueeze(1).bool()).float()
    denom = mask.sum().clamp(min=1.0)
    margin = torch.exp(-(cdf_self - cdf_other) / rank_sigma)
    rank_loss = (margin * mask).sum() / denom
    return nll + rank_alpha * rank_loss
