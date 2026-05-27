from __future__ import annotations
import numpy as np


def concordance_index(risks: np.ndarray, times: np.ndarray, events: np.ndarray) -> float:
    risks = np.asarray(risks).flatten()
    times = np.asarray(times).flatten()
    events = np.asarray(events).flatten()
    t_i = times[:, None]
    t_j = times[None, :]
    r_i = risks[:, None]
    r_j = risks[None, :]
    comparable = (t_i < t_j) & (events[:, None] == 1)
    den = int(comparable.sum())
    if den == 0:
        return 0.5
    concordant = ((r_i > r_j) & comparable).sum()
    tied = ((r_i == r_j) & comparable).sum()
    return float((concordant + 0.5 * tied) / den)
